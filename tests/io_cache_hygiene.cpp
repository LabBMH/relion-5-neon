// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH)
#include <catch2/catch.hpp>

#include <csignal>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <fstream>
#include <sstream>
#include <string>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

#include "src/fftw_plan_cache.h"
#include "src/local_cache.h"
#include "src/metadata_table.h"
#include "src/ml_optimiser.h"
#include "src/mrcs_reader.h"
#include "src/mrcs_writer.h"

namespace
{

struct ScopedEnvVar
{
	std::string name;
	bool had_old = false;
	std::string old_val;

	ScopedEnvVar(const char *k, const char *v) : name(k)
	{
		const char *cur = std::getenv(k);
		if (cur != nullptr)
		{
			had_old = true;
			old_val = cur;
		}
		if (v != nullptr)
			::setenv(k, v, 1);
		else
			::unsetenv(k);
	}

	~ScopedEnvVar()
	{
		if (had_old)
			::setenv(name.c_str(), old_val.c_str(), 1);
		else
			::unsetenv(name.c_str());
	}
};

void removeTree(const std::string &path)
{
	struct stat st;
	if (::lstat(path.c_str(), &st) != 0)
		return;
	if (S_ISDIR(st.st_mode))
	{
		DIR *d = ::opendir(path.c_str());
		if (d != nullptr)
		{
			struct dirent *e = nullptr;
			while ((e = ::readdir(d)) != nullptr)
			{
				if (std::strcmp(e->d_name, ".") == 0 || std::strcmp(e->d_name, "..") == 0)
					continue;
				removeTree(path + "/" + e->d_name);
			}
			::closedir(d);
		}
		::rmdir(path.c_str());
	}
	else
	{
		::unlink(path.c_str());
	}
}

std::string findFirstMetaFile(const std::string &dir)
{
	DIR *d = ::opendir(dir.c_str());
	if (!d)
		return "";
	struct dirent *e = nullptr;
	std::string found;
	while ((e = ::readdir(d)) != nullptr)
	{
		if (std::strcmp(e->d_name, ".") == 0 || std::strcmp(e->d_name, "..") == 0)
			continue;
		std::string full = dir + "/" + e->d_name;
		struct stat st;
		if (::lstat(full.c_str(), &st) != 0)
			continue;
		if (S_ISDIR(st.st_mode))
		{
			found = findFirstMetaFile(full);
			if (!found.empty())
				break;
		}
		else if (full.size() > 5 && full.compare(full.size() - 5, 5, ".meta") == 0)
		{
			found = full;
			break;
		}
	}
	::closedir(d);
	return found;
}

std::string readFileText(const std::string &path)
{
	std::ifstream in(path);
	std::ostringstream ss;
	ss << in.rdbuf();
	return ss.str();
}

} // namespace

TEST_CASE("Local cache boot_id invalidation, symlink resolution, and move permissions", "[io][cache]")
{
	char tmpl[] = "/tmp/relion_cache_hygiene_XXXXXX";
	char *base_c = ::mkdtemp(tmpl);
	REQUIRE(base_c != nullptr);
	const std::string base(base_c);
	const std::string cache_dir = base + "/cache";
	const std::string src_dir = base + "/src";
	REQUIRE(::mkdir(cache_dir.c_str(), 0755) == 0);
	REQUIRE(::mkdir(src_dir.c_str(), 0755) == 0);

	struct CleanupGuard {
		std::string p;
		~CleanupGuard()
		{
			relion_cache::reloadConfig();
			removeTree(p);
		}
	} cleanup{base};

	const std::string src_file = src_dir + "/stack.bin";
	{
		std::ofstream out(src_file, std::ios::binary);
		std::vector<char> payload(4096, 0x2A);
		for (size_t i = 0; i < payload.size(); ++i)
			payload[i] = static_cast<char>((i * 13 + 7) & 0xFF);
		out.write(payload.data(), static_cast<std::streamsize>(payload.size()));
		REQUIRE(out.good());
	}

	const std::string sym_file = src_dir + "/stack_link.bin";
	REQUIRE(::symlink(src_file.c_str(), sym_file.c_str()) == 0);

	// 1) FSYNC=0 mode stamps boot_id and invalidates entries from a stale boot_id
	{
		ScopedEnvVar e1("RELION_LOCAL_CACHE", "2");
		ScopedEnvVar e2("RELION_LOCAL_CACHE_DIR", cache_dir.c_str());
		ScopedEnvVar e3("RELION_LOCAL_CACHE_GB", "1");
		ScopedEnvVar e4("RELION_LOCAL_CACHE_MIN_FREE_GB", "0");
		ScopedEnvVar e5("RELION_LOCAL_CACHE_FORCE_LOCAL", "1");
		ScopedEnvVar e6("RELION_LOCAL_CACHE_FSYNC", "0");
		relion_cache::reloadConfig();
		relion_cache::resetStats();

		REQUIRE(relion_cache::isEnabled());

		auto r1 = relion_cache::openForRead(src_file);
		REQUIRE(r1.fd >= 0);
		REQUIRE(r1.from_cache);
		int fd_flags = ::fcntl(r1.fd, F_GETFD);
		REQUIRE(fd_flags >= 0);
		CHECK((fd_flags & FD_CLOEXEC) != 0);

		std::string verr;
		CHECK(relion_cache::verifyFdAgainstSource(r1.fd, r1.source_path, 0, verr));
		::close(r1.fd);

		auto st1 = relion_cache::getStats();
		CHECK(st1.misses_populated == 1);
		CHECK(st1.hits == 0);

		// Symlink resolves to the same canonical cache entry -> cache hit
		auto r_sym = relion_cache::openForRead(sym_file);
		REQUIRE(r_sym.fd >= 0);
		REQUIRE(r_sym.from_cache);
		::close(r_sym.fd);
		auto st2 = relion_cache::getStats();
		CHECK(st2.hits == 1);

		// Verify .meta has boot_id= when FSYNC=0, and mutating boot_id forces invalidation
		const std::string meta_path = findFirstMetaFile(cache_dir);
		REQUIRE(!meta_path.empty());
		std::string meta_txt = readFileText(meta_path);
		if (::access("/proc/sys/kernel/random/boot_id", R_OK) == 0)
		{
			const size_t pos = meta_txt.find("boot_id=");
			REQUIRE(pos != std::string::npos);

			// Overwrite boot_id with a fake previous boot UUID
			size_t eol = meta_txt.find('\n', pos);
			std::string mutated = meta_txt.substr(0, pos) + "boot_id=00000000-0000-0000-0000-000000000000";
			if (eol != std::string::npos)
				mutated += meta_txt.substr(eol);
			else
				mutated += "\n";
			{
				std::ofstream mout(meta_path, std::ios::binary | std::ios::trunc);
				mout << mutated;
				REQUIRE(mout.good());
			}

			auto r_after_reboot = relion_cache::openForRead(src_file);
			REQUIRE(r_after_reboot.fd >= 0);
			REQUIRE(r_after_reboot.from_cache);
			::close(r_after_reboot.fd);
			auto st3 = relion_cache::getStats();
			CHECK(st3.misses_populated == 2);
		}

		// M11: Changing ONLY st_mtim.tv_nsec (same st_size & st_mtim.tv_sec) MUST invalidate cache!
		{
			struct stat st_cur{};
			REQUIRE(::stat(src_file.c_str(), &st_cur) == 0);
			const auto before_misses = relion_cache::getStats().misses_populated;
			struct timespec ts[2];
			ts[0] = st_cur.st_atim;
			ts[1] = st_cur.st_mtim;
			ts[1].tv_nsec = (st_cur.st_mtim.tv_nsec + 123456789L) % 1000000000L;
			if (::utimensat(AT_FDCWD, src_file.c_str(), ts, 0) == 0)
			{
				struct stat st_after{};
				if (::stat(src_file.c_str(), &st_after) == 0 && st_after.st_mtim.tv_nsec != st_cur.st_mtim.tv_nsec)
				{
					auto r_ns = relion_cache::openForRead(src_file);
					REQUIRE(r_ns.fd >= 0);
					REQUIRE(r_ns.from_cache);
					::close(r_ns.fd);
					CHECK(relion_cache::getStats().misses_populated == before_misses + 1);
				}
			}
		}

		// Relative nonexistent path must fail cleanly without creating a cache entry
		auto r_missing = relion_cache::openForRead("definitely_missing_relion_cache_test_file.mrcs");
		CHECK(r_missing.fd == -1);
		CHECK(!r_missing.from_cache);

		// ingestFromLocalFile(move_local=true) must chmod 0600 staged file to readable 0664-masked mode
		const std::string src_ingest = src_dir + "/ingest_target.bin";
		const std::string staged_file = cache_dir + "/staged_0600.bin";
		{
			std::ofstream o1(src_ingest, std::ios::binary);
			std::ofstream o2(staged_file, std::ios::binary);
			std::string body(1024, 'Z');
			o1.write(body.data(), static_cast<std::streamsize>(body.size()));
			o2.write(body.data(), static_cast<std::streamsize>(body.size()));
		}
		REQUIRE(::chmod(staged_file.c_str(), 0600) == 0);
		REQUIRE(relion_cache::ingestFromLocalFile(src_ingest, staged_file, true));

		auto r_ing = relion_cache::openForRead(src_ingest);
		REQUIRE(r_ing.fd >= 0);
		REQUIRE(r_ing.from_cache);
		struct stat blob_st;
		REQUIRE(::fstat(r_ing.fd, &blob_st) == 0);
		CHECK((blob_st.st_mode & 0444) == 0444);
		::close(r_ing.fd);
	}

	// 2) FSYNC=1 mode omits boot_id so fsynced entries persist across reboots
	{
		const std::string cache_dir_fsync = base + "/cache_fsync";
		REQUIRE(::mkdir(cache_dir_fsync.c_str(), 0755) == 0);
		ScopedEnvVar e1("RELION_LOCAL_CACHE", "1");
		ScopedEnvVar e2("RELION_LOCAL_CACHE_DIR", cache_dir_fsync.c_str());
		ScopedEnvVar e3("RELION_LOCAL_CACHE_GB", "1");
		ScopedEnvVar e4("RELION_LOCAL_CACHE_MIN_FREE_GB", "0");
		ScopedEnvVar e5("RELION_LOCAL_CACHE_FORCE_LOCAL", "1");
		ScopedEnvVar e6("RELION_LOCAL_CACHE_FSYNC", "1");
		relion_cache::reloadConfig();

		auto r = relion_cache::openForRead(src_file);
		REQUIRE(r.fd >= 0);
		REQUIRE(r.from_cache);
		::close(r.fd);

		const std::string meta_path = findFirstMetaFile(cache_dir_fsync);
		REQUIRE(!meta_path.empty());
		std::string meta_txt = readFileText(meta_path);
		CHECK(meta_txt.find("boot_id=") == std::string::npos);
	}
}

TEST_CASE("MrcsFastReader and MrcsBufferedStackWriter set FD_CLOEXEC and round-trip stacks", "[io][mrcs]")
{
	char tmpl[] = "/tmp/relion_mrcs_hygiene_XXXXXX";
	char *base_c = ::mkdtemp(tmpl);
	REQUIRE(base_c != nullptr);
	const std::string base(base_c);
	struct CleanupGuard {
		std::string p;
		~CleanupGuard()
		{
			relion_cache::reloadConfig();
			removeTree(p);
		}
	} cleanup{base};

	const int nx = 16, ny = 16, n_slices = 5;
	std::vector<std::vector<float> > slices((size_t)n_slices, std::vector<float>((size_t)(nx * ny)));
	for (int s = 0; s < n_slices; ++s)
		for (int i = 0; i < nx * ny; ++i)
			slices[(size_t)s][(size_t)i] = static_cast<float>((s + 1) * 3.25f + (i - 128) * 0.125f);

	ScopedEnvVar disable_cache("RELION_LOCAL_CACHE", "0");
	relion_cache::reloadConfig();

	// Test BOTH float32 (M13) and float16 (M14) with out-of-order gapped slice reads [4, 1, 3]
	for (int is_f16 = 0; is_f16 <= 1; ++is_f16)
	{
		const std::string spath = base + (is_f16 ? "/test_stack_f16.mrcs" : "/test_stack_f32.mrcs");
		{
			relion_io::MrcsBufferedStackWriter writer;
			writer.open(spath, nx, ny, 1.5, is_f16 != 0,
			            relion_io::MrcsBufferedStackWriter::StatsMode::GLOBAL_STDDEV);
			for (int s = 0; s < n_slices; ++s)
				writer.appendSliceFromFP32(slices[(size_t)s].data());
			writer.finalize();
		}

		MrcsFastReader::MrcsFdCache cache;
		auto entry = cache.acquire(spath);
		REQUIRE(entry != nullptr);
		REQUIRE(entry->fd >= 0);
		int fd_flags = ::fcntl(entry->fd, F_GETFD);
		REQUIRE(fd_flags >= 0);
		CHECK((fd_flags & FD_CLOEXEC) != 0);
		CHECK(entry->meta.nx == nx);
		CHECK(entry->meta.ny == ny);
		CHECK(entry->meta.nz == n_slices);
		CHECK(entry->meta.mode == (is_f16 ? 12 : 2));

		// Out-of-order gapped read: slices 0, 2, 4 mapped to dst_index 2, 0, 1 (catches M13 gap offset & M14 f16 encoding!)
		std::vector<MrcsFastReader::SliceRequest> reqs = {
			{0, 2},
			{2, 0},
			{4, 1},
		};
		std::vector<uint8_t> scratch;
		std::vector<std::vector<RFLOAT> > out_imgs(3, std::vector<RFLOAT>((size_t)(nx * ny), (RFLOAT)0.0));
		REQUIRE(MrcsFastReader::readSortedStackRaw(
			FileName(spath), reqs, scratch,
			[&](size_t dst_idx, const uint8_t *raw, const MrcsFastReader::MrcsStackMeta &m) -> bool {
				MrcsFastReader::decodeSlice<RFLOAT>(raw, (size_t)(m.nx * m.ny), m.mode, m.swap, out_imgs[dst_idx].data());
				return true;
			},
			false, (8ULL << 20), &cache));

		const double tol = is_f16 ? 0.05 : 1e-6;
		for (const auto &rq : reqs)
		{
			const auto &expected = slices[(size_t)rq.slice_idx];
			const auto &actual = out_imgs[rq.dst_index];
			double max_err = 0.0;
			for (int i = 0; i < nx * ny; ++i)
				max_err = std::max(max_err, std::fabs((double)actual[(size_t)i] - (double)expected[(size_t)i]));
			INFO("is_f16=" << is_f16 << " slice=" << rq.slice_idx << " dst=" << rq.dst_index << " max_err=" << max_err);
			CHECK(max_err <= tol);
		}
	}
}

TEST_CASE("AlignedPlanCache2D and AlignedFloatPlanCache2D preserve FFTW plan thread count", "[fftw][hygiene]")
{
	const int prev = FourierTransformer::getFftwPlanThreads();
	REQUIRE(prev >= 1);

	struct ThreadRestoreGuard {
		int p;
		~ThreadRestoreGuard()
		{
			FourierTransformer::setFftwPlanThreads(p);
		}
	} restore{prev};

#if defined(HAVE_FFTW_THREADS) && !defined(MKLFFT)
	auto probeDoublePlanThreaded = []() -> bool {
		double *r = static_cast<double *>(fftw_malloc(128 * 128 * sizeof(double)));
		fftw_complex *c = static_cast<fftw_complex *>(fftw_malloc(128 * 65 * sizeof(fftw_complex)));
		fftw_plan p = fftw_plan_dft_r2c_2d(128, 128, r, c, FFTW_ESTIMATE);
		char *s = fftw_sprint_plan(p);
		bool threaded = (s != nullptr && std::strstr(s, "-thr-") != nullptr);
		std::free(s);
		fftw_destroy_plan(p);
		fftw_free(r);
		fftw_free(c);
		return threaded;
	};
	auto probeFloatPlanThreaded = []() -> bool {
		float *r = static_cast<float *>(fftwf_malloc(128 * 128 * sizeof(float)));
		fftwf_complex *c = static_cast<fftwf_complex *>(fftwf_malloc(128 * 65 * sizeof(fftwf_complex)));
		fftwf_plan p = fftwf_plan_dft_r2c_2d(128, 128, r, c, FFTW_ESTIMATE);
		char *s = fftwf_sprint_plan(p);
		bool threaded = (s != nullptr && std::strstr(s, "-thr-") != nullptr);
		std::free(s);
		fftwf_destroy_plan(p);
		fftwf_free(r);
		fftwf_free(c);
		return threaded;
	};

	fftw_init_threads();
	fftwf_init_threads();
	fftw_plan_with_nthreads(1);
	fftwf_plan_with_nthreads(1);
	FourierTransformer::setFftwPlanThreads(2);
#ifdef RELION_SINGLE_PRECISION
	REQUIRE(probeFloatPlanThreaded());
	REQUIRE(!probeDoublePlanThreaded());
#else
	REQUIRE(probeDoublePlanThreaded());
	REQUIRE(!probeFloatPlanThreaded());
#endif
#endif

	fftw_plan p_r2c = relion_fftw::AlignedPlanCache2D::getR2C(32, 32);
	fftw_plan p_c2r = relion_fftw::AlignedPlanCache2D::getC2R(32, 32);
	REQUIRE(p_r2c != nullptr);
	REQUIRE(p_c2r != nullptr);

	fftwf_plan pf_r2c = relion_fftw::AlignedFloatPlanCache2D::getR2C(32, 32);
	fftwf_plan pf_c2r = relion_fftw::AlignedFloatPlanCache2D::getUnalignedC2R(32, 32);
	REQUIRE(pf_r2c != nullptr);
	REQUIRE(pf_c2r != nullptr);

#if defined(HAVE_FFTW_THREADS) && !defined(MKLFFT)
	CHECK(FourierTransformer::getFftwPlanThreads() == 2);
#ifdef RELION_SINGLE_PRECISION
	CHECK(probeFloatPlanThreaded());
	CHECK(!probeDoublePlanThreaded());
#else
	CHECK(probeDoublePlanThreaded());
	CHECK(!probeFloatPlanThreaded());
#endif
#else
	CHECK(FourierTransformer::getFftwPlanThreads() == prev);
#endif
}

namespace
{
struct ScopedRmDirIoHygiene
{
	std::string path;
	~ScopedRmDirIoHygiene()
	{
		if (!path.empty())
		{
			int rc = ::system(("rm -rf " + path).c_str());
			(void)rc;
		}
	}
};
} // namespace

TEST_CASE("P5-01 openExclusiveTempFile never overwrites existing file and flock guards sweeper", "[v5011][p501][io_cache]")
{
	char tmpl[] = "/tmp/relion_p501_XXXXXX";
	char *dir = ::mkdtemp(tmpl);
	REQUIRE(dir != nullptr);
	const std::string root(dir);
	ScopedRmDirIoHygiene guard{root};

	// 1. Two rapid exclusive temp files with the same prefix MUST get distinct paths
	std::string p1, p2;
	int fd1 = relion_io::openExclusiveTempFile(root + "/mrcs", ".mrcs", p1, 0664, true);
	REQUIRE(fd1 >= 0);
	int fd2 = relion_io::openExclusiveTempFile(root + "/mrcs", ".mrcs", p2, 0664, true);
	REQUIRE(fd2 >= 0);
	CHECK(p1 != p2);
	const char *msg1 = "PAYLOAD_A";
	const char *msg2 = "PAYLOAD_B";
	REQUIRE(::write(fd1, msg1, std::strlen(msg1)) == (ssize_t)std::strlen(msg1));
	REQUIRE(::write(fd2, msg2, std::strlen(msg2)) == (ssize_t)std::strlen(msg2));

	// 2. While fd1 holds LOCK_EX, a non-blocking LOCK_EX probe MUST fail (protecting cross-namespace live files)
	int probe = ::open(p1.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
	REQUIRE(probe >= 0);
	CHECK(::flock(probe, LOCK_EX | LOCK_NB) == -1);
	::close(probe);
	::close(fd1);
	::close(fd2);

	// After fd1 closes, lock is released cleanly
	probe = ::open(p1.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
	REQUIRE(probe >= 0);
	CHECK(::flock(probe, LOCK_EX | LOCK_NB) == 0);
	::close(probe);
}

TEST_CASE("P5-03 Disk-full / RLIMIT_FSIZE STAR write throws and preserves pre-existing valid file", "[v5011][p503][io_cache]")
{
	char tmpl[] = "/tmp/relion_p503_XXXXXX";
	char *dir = ::mkdtemp(tmpl);
	REQUIRE(dir != nullptr);
	const std::string root(dir);
	ScopedRmDirIoHygiene guard{root};
	const std::string star_path = root + "/particles.star";

	// Pre-populate a known valid STAR file
	const std::string orig_content = "\ndata_particles\n\nloop_\n_rlnImageName #1\n000001@orig.mrcs\n";
	{
		std::ofstream ofs(star_path, std::ios::binary);
		ofs << orig_content;
	}

	// Fork child so RLIMIT_FSIZE cannot affect the parent Catch2 process
	pid_t pid = ::fork();
	REQUIRE(pid >= 0);
	if (pid == 0)
	{
		std::signal(SIGXFSZ, SIG_IGN);
		struct rlimit rl{};
		rl.rlim_cur = 64 * 1024; // 64 KiB cap
		rl.rlim_max = 64 * 1024;
		if (::setrlimit(RLIMIT_FSIZE, &rl) != 0)
			::_exit(90);

		MetaDataTable mdt;
		mdt.setName("particles");
		for (int i = 0; i < 6000; i++)
		{
			mdt.addObject();
			mdt.setValue(EMDL_IMAGE_NAME, std::to_string(i + 1) + "@very_long_particle_stack_name_for_fsize_test.mrcs");
		}
		try
		{
			mdt.write(star_path);
			::_exit(2); // BUG: silently succeeded despite EFBIG!
		}
		catch (const RelionError &)
		{
			::_exit(0); // Expected: threw cleanly without replacing orig file
		}
		catch (...)
		{
			::_exit(3);
		}
	}

	int status = 0;
	REQUIRE(::waitpid(pid, &status, 0) == pid);
	REQUIRE(WIFEXITED(status));
	CHECK(WEXITSTATUS(status) == 0);

	// Original STAR file MUST remain byte-for-byte identical, and .tmp cleaned up
	std::ifstream ifs(star_path, std::ios::binary);
	std::stringstream ss;
	ss << ifs.rdbuf();
	CHECK(ss.str() == orig_content);
	CHECK_FALSE(exists(star_path + ".tmp"));
}

TEST_CASE("P5-05 sweepStaleAutoScratchDirs removes unlocked stale dirs and preserves locked live dirs", "[v5011][p505][io_cache]")
{
	char tmpl[] = "/tmp/relion_p505_XXXXXX";
	char *dir = ::mkdtemp(tmpl);
	REQUIRE(dir != nullptr);
	const std::string root(dir);
	ScopedRmDirIoHygiene guard{root};

	const std::string stale_dir = root + "/relion_auto_stale_test";
	const std::string live_dir = root + "/relion_auto_live_test";
	REQUIRE(::mkdir(stale_dir.c_str(), 0700) == 0);
	REQUIRE(::mkdir(live_dir.c_str(), 0700) == 0);

	// Create unlocked lockfile + payload in stale_dir (simulates SIGKILL'd process)
	{
		std::ofstream lf(stale_dir + "/.relion_auto.lock");
		std::ofstream pf(stale_dir + "/particles.mrcs");
		pf << "stale_bytes";
	}
	// Hold LOCK_SH in live_dir (simulates live process)
	int live_fd = ::open((live_dir + "/.relion_auto.lock").c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0600);
	REQUIRE(live_fd >= 0);
	REQUIRE(::flock(live_fd, LOCK_SH | LOCK_NB) == 0);

	MlOptimiser::sweepStaleAutoScratchDirs(root);

	struct stat st{};
	CHECK(::stat(stale_dir.c_str(), &st) != 0); // stale dir removed!
	CHECK(::stat(live_dir.c_str(), &st) == 0);  // live dir preserved!

	::close(live_fd);
	// Now that live_fd is closed, next sweep removes live_dir too
	MlOptimiser::sweepStaleAutoScratchDirs(root);
	CHECK(::stat(live_dir.c_str(), &st) != 0);
}
