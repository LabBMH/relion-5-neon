// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH)
// Pre-flight probe before MPI_Win_allocate_shared so unavailable, read-only,
// or exhausted shared-memory backing directories cleanly select non-SHM
// fallback work distribution without hanging or aborting inside OpenMPI.
#ifndef RELION_MPI_SHM_UTIL_H_
#define RELION_MPI_SHM_UTIL_H_

#include <mpi.h>

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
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

	const size_t probe_bytes = std::max<size_t>(bytes, 4096U);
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
	const char *disable_env = std::getenv("RELION_MPI_SHM_DISABLE");
	if (disable_env != NULL && disable_env[0] != '\0' && std::atoi(disable_env) != 0)
	{
		local_ok = 0;
	}
	else
	{
		const char *osc_dir = std::getenv("OMPI_MCA_osc_sm_backing_directory");
		const char *shmem_dir = std::getenv("OMPI_MCA_shmem_mmap_backing_file_base_dir");
		if (osc_dir != NULL && osc_dir[0] != '\0')
		{
			local_ok = (shm_rank == 0)
				? (detail::probeBackingDirLeader(osc_dir, bytes) ? 1 : 0)
				: (detail::probeBackingDirPeer(osc_dir) ? 1 : 0);
		}
		else if (shmem_dir != NULL && shmem_dir[0] != '\0')
		{
			local_ok = (shm_rank == 0)
				? (detail::probeBackingDirLeader(shmem_dir, bytes) ? 1 : 0)
				: (detail::probeBackingDirPeer(shmem_dir) ? 1 : 0);
		}
		else
		{
			bool ok = (shm_rank == 0)
				? detail::probeBackingDirLeader("/dev/shm", bytes)
				: detail::probeBackingDirPeer("/dev/shm");
			if (!ok)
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

} // namespace relion_mpi

#endif // RELION_MPI_SHM_UTIL_H_
