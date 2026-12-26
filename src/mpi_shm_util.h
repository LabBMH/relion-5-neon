// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH)
// Pre-flight probe before MPI_Win_allocate_shared so unavailable, read-only,
// or exhausted shared-memory backing directories cleanly select non-SHM
// fallback work distribution without hanging or aborting inside OpenMPI.
#ifndef RELION_MPI_SHM_UTIL_H_
#define RELION_MPI_SHM_UTIL_H_

#include <mpi.h>
#include "src/neon_env.h"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace relion_mpi
{

namespace detail
{

inline bool probeBackingDirLeader(const std::string &dir, size_t bytes)
{
	if (dir.empty())
		return false;

	struct stat st;
	if (stat(dir.c_str(), &st) != 0 || !S_ISDIR(st.st_mode))
		return false;
	if (access(dir.c_str(), R_OK | W_OK | X_OK) != 0)
		return false;

	std::string tmpl = dir;
	if (tmpl.back() != '/')
		tmpl.push_back('/');
	tmpl += ".relion_shm_probe_XXXXXX";

	std::vector<char> path_buf(tmpl.begin(), tmpl.end());
	path_buf.push_back('\0');
	int fd = mkstemp(path_buf.data());
	if (fd < 0)
		return false;
	// Unlink immediately so the probe file can never leak even on SIGKILL.
	unlink(path_buf.data());

	// Account for OpenMPI osc/sm + btl/vader (~4.19 MiB) backing-file overhead.
	const size_t overhead = (8ULL << 20);
	const size_t probe_bytes = (bytes <= std::numeric_limits<size_t>::max() - overhead)
		? (bytes + overhead)
		: std::numeric_limits<size_t>::max();
	int alloc_rc = posix_fallocate(fd, 0, static_cast<off_t>(probe_bytes));
	if (alloc_rc != 0)
	{
		if (alloc_rc == EOPNOTSUPP || alloc_rc == EINVAL)
		{
			// Filesystem does not support posix_fallocate; write explicit zeros to confirm real space.
			const size_t chunk_sz = 4096U;
			char zeros[chunk_sz];
			std::memset(zeros, 0, chunk_sz);
			size_t written = 0;
			while (written < probe_bytes)
			{
				const size_t to_write = std::min(chunk_sz, probe_bytes - written);
				ssize_t w = pwrite(fd, zeros, to_write, static_cast<off_t>(written));
				if (w <= 0)
				{
					if (w < 0 && errno == EINTR)
						continue;
					close(fd);
					return false;
				}
				written += static_cast<size_t>(w);
			}
		}
		else
		{
			close(fd);
			return false;
		}
	}

	void *mapped = mmap(NULL, probe_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
	close(fd);
	if (mapped == MAP_FAILED)
		return false;

	volatile char *p = static_cast<volatile char*>(mapped);
	p[0] = 0;
	p[probe_bytes - 1] = 0;
	munmap(mapped, probe_bytes);
	return true;
}

inline bool probeBackingDirPeer(const std::string &dir)
{
	if (dir.empty())
		return false;
	struct stat st;
	if (stat(dir.c_str(), &st) != 0 || !S_ISDIR(st.st_mode))
		return false;
	return access(dir.c_str(), R_OK | X_OK) == 0;
}

} // namespace detail

// Collectively check across `shm_comm` whether `MPI_Win_allocate_shared` of `bytes`
// can safely succeed on the configured backing directory before calling into MPI.
// Returns true iff every rank in `shm_comm` confirms the backing directory is usable.
inline bool canAllocateSharedWindow(MPI_Comm shm_comm, size_t bytes)
{
	if (shm_comm == MPI_COMM_NULL)
		return false;

	int shm_rank = 0;
	if (MPI_Comm_rank(shm_comm, &shm_rank) != MPI_SUCCESS)
		return false;

	int local_ok = 1;
	if (neon_env::disableFlag("RELION_MPI_SHM_DISABLE"))
	{
		local_ok = 0;
	}
	else
	{
		const char *osc_dir = std::getenv("OMPI_MCA_osc_sm_backing_directory");
		const char *vader_dir = std::getenv("OMPI_MCA_btl_vader_backing_directory");
		const char *shmem_dir = std::getenv("OMPI_MCA_shmem_mmap_backing_file_base_dir");
		const char *explicit_dir = NULL;
		if (osc_dir != NULL && osc_dir[0] != '\0')
			explicit_dir = osc_dir;
		else if (vader_dir != NULL && vader_dir[0] != '\0')
			explicit_dir = vader_dir;
		else if (shmem_dir != NULL && shmem_dir[0] != '\0')
			explicit_dir = shmem_dir;

		if (explicit_dir != NULL)
		{
			local_ok = (shm_rank == 0)
				? (detail::probeBackingDirLeader(explicit_dir, bytes) ? 1 : 0)
				: (detail::probeBackingDirPeer(explicit_dir) ? 1 : 0);
		}
		else
		{
			// Do NOT fall back to probing /tmp when /dev/shm exists (stat("/dev/shm") == 0):
			// OpenMPI targets /dev/shm when it exists and will fail with ENOSPC instead of falling back to /tmp.
			struct stat shm_st;
			const bool dev_shm_exists = (stat("/dev/shm", &shm_st) == 0);
			bool ok = false;
			if (dev_shm_exists)
			{
				ok = (shm_rank == 0)
					? detail::probeBackingDirLeader("/dev/shm", bytes)
					: detail::probeBackingDirPeer("/dev/shm");
			}
			else
			{
				ok = (shm_rank == 0)
					? detail::probeBackingDirLeader("/tmp", bytes)
					: detail::probeBackingDirPeer("/tmp");
			}
			local_ok = ok ? 1 : 0;
		}
	}

	int all_ok = 0;
	if (MPI_Allreduce(&local_ok, &all_ok, 1, MPI_INT, MPI_MIN, shm_comm) != MPI_SUCCESS)
		return false;
	return all_ok == 1;
}

// Collective-safe MPI_Win_allocate_shared + MPI_Win_shared_query helper.
//
// Guarantees:
//  1. Temporarily installs MPI_ERRORS_RETURN on `shm_comm` (and on the newly
//     created window for MPI_Win_shared_query) and always restores the previous
//     error handler (freeing non-predefined handles per MPI-3.1).
//  2. Reduces allocation success across ALL ranks in `shm_comm`. If ANY rank
//     fails MPI_Win_allocate_shared, DOES NOT call collective MPI_Win_free on
//     partial ranks (which would deadlock MPI); returns false with `*win_out = MPI_WIN_NULL`.
//  3. Once all ranks hold a valid window, queries `query_rank` and verifies
//     `queried_size >= expected_min_bytes` and `shared_base != nullptr`, reducing
//     across `shm_comm`. If ANY rank fails the query, calls collective
//     `MPI_Win_free(&win)` on all ranks (100% collective-safe) and returns false.
inline bool allocateSharedWindowSafe(
	MPI_Comm shm_comm,
	MPI_Aint local_bytes,
	int disp_unit,
	MPI_Info info,
	int query_rank,
	void **local_base_out,
	void **shared_base_out,
	MPI_Win *win_out,
	MPI_Aint expected_min_bytes = 0)
{
	if (local_base_out != NULL)
		*local_base_out = NULL;
	if (shared_base_out != NULL)
		*shared_base_out = NULL;
	if (win_out != NULL)
		*win_out = MPI_WIN_NULL;

	if (shm_comm == MPI_COMM_NULL || win_out == NULL || local_bytes < 0 || expected_min_bytes < 0)
		return false;

	// Pre-flight check backing directory writability & space BEFORE invoking OpenMPI's
	// osc/sm MPI_Win_allocate_shared (which can hang internally when the backing directory
	// is missing or out of space on a subset of ranks).
	{
		long long local_b = static_cast<long long>(local_bytes);
		long long total_b = 0;
		if (MPI_Allreduce(&local_b, &total_b, 1, MPI_LONG_LONG, MPI_SUM, shm_comm) != MPI_SUCCESS || total_b < 0)
			return false;
		const size_t probe_bytes = (total_b > 0) ? static_cast<size_t>(total_b) : static_cast<size_t>(4096);
		if (!canAllocateSharedWindow(shm_comm, probe_bytes))
			return false;
	}

	auto freeCustomErrhandler = [](MPI_Errhandler &eh) {
		if (eh != MPI_ERRHANDLER_NULL &&
		    eh != MPI_ERRORS_ARE_FATAL &&
		    eh != MPI_ERRORS_RETURN
#ifdef MPI_ERRORS_ABORT
		    && eh != MPI_ERRORS_ABORT
#endif
		   )
		{
			MPI_Errhandler_free(&eh);
		}
		eh = MPI_ERRHANDLER_NULL;
	};

	MPI_Errhandler prev_comm_eh = MPI_ERRHANDLER_NULL;
	const bool got_comm_eh =
		(MPI_Comm_get_errhandler(shm_comm, &prev_comm_eh) == MPI_SUCCESS &&
		 prev_comm_eh != MPI_ERRHANDLER_NULL);
	if (got_comm_eh)
		MPI_Comm_set_errhandler(shm_comm, MPI_ERRORS_RETURN);

	auto restoreCommEh = [&]() {
		if (got_comm_eh)
		{
			MPI_Comm_set_errhandler(shm_comm, prev_comm_eh);
			freeCustomErrhandler(prev_comm_eh);
		}
	};

	MPI_Win win = MPI_WIN_NULL;
	void *local_base = NULL;
	const int rc = MPI_Win_allocate_shared(local_bytes, disp_unit, info, shm_comm, &local_base, &win);
	const int local_alloc_ok =
		(rc == MPI_SUCCESS && win != MPI_WIN_NULL && (local_bytes == 0 || local_base != NULL)) ? 1 : 0;

	int all_alloc_ok = 0;
	const int alloc_red_rc = MPI_Allreduce(&local_alloc_ok, &all_alloc_ok, 1, MPI_INT, MPI_MIN, shm_comm);
	if (alloc_red_rc != MPI_SUCCESS || all_alloc_ok != 1)
	{
		// NEVER call collective MPI_Win_free on partial ranks (would deadlock MPI).
		restoreCommEh();
		return false;
	}

	// All ranks in shm_comm now hold a valid window; set MPI_ERRORS_RETURN on the
	// window itself so MPI_Win_shared_query errors return rather than aborting.
	MPI_Errhandler prev_win_eh = MPI_ERRHANDLER_NULL;
	const bool got_win_eh =
		(MPI_Win_get_errhandler(win, &prev_win_eh) == MPI_SUCCESS &&
		 prev_win_eh != MPI_ERRHANDLER_NULL);
	if (got_win_eh)
		MPI_Win_set_errhandler(win, MPI_ERRORS_RETURN);

	MPI_Aint qsize = 0;
	int qdisp = 0;
	void *qbase = NULL;
	const int qrc = MPI_Win_shared_query(win, query_rank, &qsize, &qdisp, &qbase);
	const int local_query_ok =
		(qrc == MPI_SUCCESS && qbase != NULL && qsize >= expected_min_bytes) ? 1 : 0;

	int all_query_ok = 0;
	const int query_red_rc = MPI_Allreduce(&local_query_ok, &all_query_ok, 1, MPI_INT, MPI_MIN, shm_comm);

	if (got_win_eh)
	{
		MPI_Win_set_errhandler(win, prev_win_eh);
		freeCustomErrhandler(prev_win_eh);
	}

	if (query_red_rc != MPI_SUCCESS || all_query_ok != 1)
	{
		// Every rank holds a valid window, so collective MPI_Win_free is safe when Allreduce succeeded.
		if (query_red_rc == MPI_SUCCESS)
			MPI_Win_free(&win);
		restoreCommEh();
		return false;
	}

	restoreCommEh();
	if (local_base_out != NULL)
		*local_base_out = local_base;
	if (shared_base_out != NULL)
		*shared_base_out = qbase;
	*win_out = win;
	return true;
}

} // namespace relion_mpi

#endif // RELION_MPI_SHM_UTIL_H_
