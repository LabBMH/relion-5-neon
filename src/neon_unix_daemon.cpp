// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
#include "src/neon_unix_daemon.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <limits.h>
#include <signal.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/statvfs.h>
#include <sys/time.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

extern char **environ;

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif

namespace neon_daemon {

namespace {

// Async-signal-safe registry of active /dev/shm temp files so SIGTERM/SIGINT does not leak blobs.
static const int kMaxActiveShmSlots = 48;
static char g_active_shm_paths[kMaxActiveShmSlots][PATH_MAX];
static std::atomic<int> g_active_shm_state[kMaxActiveShmSlots]; // 0=free, 1=writing, 2=active
static_assert(std::atomic<int>::is_always_lock_free, "atomic<int> must be lock-free for signal safety");
static std::atomic<bool> g_shm_sig_installed{false};
static struct sigaction g_prev_sigterm;
static struct sigaction g_prev_sigint;
static std::atomic<bool> g_has_prev_sigterm{false};
static std::atomic<bool> g_has_prev_sigint{false};

void shmSignalHandler(int sig)
{
	const int saved_errno = errno;
	for (int i = 0; i < kMaxActiveShmSlots; i++)
	{
		if (g_active_shm_state[i].load(std::memory_order_acquire) == 2 && g_active_shm_paths[i][0] != '\0')
			unlink(g_active_shm_paths[i]);
	}
	const struct sigaction *prev = NULL;
	if (sig == SIGTERM && g_has_prev_sigterm.load(std::memory_order_acquire))
		prev = &g_prev_sigterm;
	else if (sig == SIGINT && g_has_prev_sigint.load(std::memory_order_acquire))
		prev = &g_prev_sigint;

	if (prev != NULL && !(!(prev->sa_flags & SA_SIGINFO) && prev->sa_handler == shmSignalHandler))
		sigaction(sig, prev, NULL);
	else
		std::signal(sig, SIG_DFL);
	errno = saved_errno;
	raise(sig);
}

void installShmSignalHandlers()
{
	if (!g_shm_sig_installed.exchange(true, std::memory_order_acq_rel))
	{
		auto installOne = [](int sig, struct sigaction &prev_out, std::atomic<bool> &has_prev) {
			struct sigaction prev;
			std::memset(&prev, 0, sizeof(prev));
			if (sigaction(sig, NULL, &prev) == 0)
			{
				if (!(prev.sa_flags & SA_SIGINFO) && prev.sa_handler == SIG_IGN)
					return; // Preserve SIG_IGN (e.g. nohup)
				prev_out = prev;
				has_prev.store(true, std::memory_order_release);
			}
			struct sigaction sa;
			std::memset(&sa, 0, sizeof(sa));
			sa.sa_handler = shmSignalHandler;
			sigemptyset(&sa.sa_mask);
			sa.sa_flags = SA_RESETHAND;
			sigaction(sig, &sa, NULL);
		};
		installOne(SIGTERM, g_prev_sigterm, g_has_prev_sigterm);
		installOne(SIGINT, g_prev_sigint, g_has_prev_sigint);
	}
}

} // anonymous namespace

std::string jsonEscape(const std::string &s)
{
	std::string out;
	out.reserve(s.size() + 8);
	for (unsigned char c : s)
	{
		switch (c)
		{
		case '"':  out += "\\\""; break;
		case '\\': out += "\\\\"; break;
		case '\b': out += "\\b"; break;
		case '\f': out += "\\f"; break;
		case '\n': out += "\\n"; break;
		case '\r': out += "\\r"; break;
		case '\t': out += "\\t"; break;
		default:
			if (c < 0x20)
			{
				char buf[8];
				std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
				out += buf;
			}
			else
			{
				out.push_back((char)c);
			}
			break;
		}
	}
	return out;
}

bool responseIsOk(const std::string &resp_line, std::string &err_out, const char *daemon_name)
{
	if (resp_line.find("\"status\":\"error\"") != std::string::npos ||
	    resp_line.find("\"status\": \"error\"") != std::string::npos)
	{
		err_out = resp_line;
		return false;
	}
	if (resp_line.find("\"status\":\"ok\"") != std::string::npos ||
	    resp_line.find("\"status\": \"ok\"") != std::string::npos)
		return true;
	err_out = resp_line.empty()
		? (std::string("Empty response from ") + (daemon_name ? daemon_name : "Neon") + " daemon")
		: resp_line;
	return false;
}

bool extractJsonIntField(const std::string &json, const std::string &key, long long &val_out)
{
	const std::string pat = "\"" + key + "\"";
	size_t pos = json.find(pat);
	if (pos == std::string::npos)
		return false;
	pos = json.find(':', pos + pat.size());
	if (pos == std::string::npos)
		return false;
	pos++;
	while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t'))
		pos++;
	char *endp = NULL;
	val_out = std::strtoll(json.c_str() + pos, &endp, 10);
	return (endp != NULL && endp != json.c_str() + pos);
}

bool hasShmSpace(const std::string &dir, uint64_t required_bytes)
{
	struct statvfs st;
	if (statvfs(dir.c_str(), &st) != 0)
		return false;
	const uint64_t avail = (uint64_t)st.f_bavail * (uint64_t)st.f_frsize;
	return avail > required_bytes;
}

std::string chooseSocketBaseDir()
{
	if (access("/dev/shm", W_OK | X_OK) == 0)
		return "/dev/shm";
	return "/tmp";
}

std::string resolveSiblingExecutable(const std::string &exe_name)
{
	if (exe_name.empty() || exe_name.find('/') != std::string::npos)
		return exe_name;
#ifdef __linux__
	char exe_path[PATH_MAX];
	ssize_t n = readlink("/proc/self/exe", exe_path, sizeof(exe_path) - 1);
	if (n > 0)
	{
		exe_path[n] = '\0';
		std::string dir(exe_path);
		size_t slash = dir.find_last_of('/');
		if (slash != std::string::npos)
		{
			std::string candidate = dir.substr(0, slash + 1) + exe_name;
			if (access(candidate.c_str(), X_OK) == 0)
				return candidate;
		}
	}
#endif
	return exe_name;
}

bool writeFloatBinaryFile(const std::string &path, const float *buf, size_t count)
{
	int fd = open(path.c_str(), O_CREAT | O_WRONLY | O_TRUNC | O_CLOEXEC, 0600);
	if (fd < 0)
		return false;
	const unsigned char *p = reinterpret_cast<const unsigned char*>(buf);
	size_t remaining = count * sizeof(float);
	while (remaining > 0)
	{
		ssize_t n = write(fd, p, remaining);
		if (n < 0)
		{
			if (errno == EINTR) continue;
			close(fd);
			unlink(path.c_str());
			return false;
		}
		p += (size_t)n;
		remaining -= (size_t)n;
	}
	if (close(fd) != 0)
	{
		unlink(path.c_str());
		return false;
	}
	return true;
}

bool spawnDaemonProcess(const std::string &exe, const std::vector<std::string> &argv_str, pid_t &pid_out)
{
	pid_out = -1;
	std::vector<char*> argv_c;
	argv_c.reserve(argv_str.size() + 1);
	for (size_t i = 0; i < argv_str.size(); i++)
		argv_c.push_back(const_cast<char*>(argv_str[i].c_str()));
	argv_c.push_back(NULL);

	// Use posix_spawnp (CLONE_VM | CLONE_VFORK on modern glibc) to avoid unsafe COW fork()
	// over active CUDA/MPI/RDMA contexts, close inherited FDs >= 3, and preserve environ verbatim.
	posix_spawn_file_actions_t actions;
	if (posix_spawn_file_actions_init(&actions) != 0)
		return false;
	posix_spawn_file_actions_addopen(&actions, STDIN_FILENO, "/dev/null", O_RDONLY, 0);
#if defined(__GLIBC__) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 34))
	posix_spawn_file_actions_addclosefrom_np(&actions, 3);
#elif defined(__linux__)
	if (DIR *dp = opendir("/proc/self/fd"))
	{
		int dir_fd = dirfd(dp);
		struct dirent *de;
		while ((de = readdir(dp)) != NULL)
		{
			char *endp = NULL;
			long fd = std::strtol(de->d_name, &endp, 10);
			if (endp != de->d_name && *endp == '\0' && fd >= 3 && fd != dir_fd)
				posix_spawn_file_actions_addclose(&actions, (int)fd);
		}
		closedir(dp);
	}
#endif

	pid_t pid = -1;
	const int spawn_rc = posix_spawnp(&pid, exe.c_str(), &actions, NULL, argv_c.data(), environ);
	posix_spawn_file_actions_destroy(&actions);
	if (spawn_rc != 0 || pid <= 0)
		return false;
	pid_out = pid;
	return true;
}

bool waitForDaemonReady(
		pid_t &child_pid,
		const std::string &sock_path,
		int max_polls,
		int poll_us,
		const std::function<bool(bool &stop_early)> &probe_fn)
{
	for (int i = 0; i < max_polls; i++)
	{
		int status = 0;
		const pid_t w = waitpid(child_pid, &status, WNOHANG);
		if (w == child_pid || (w < 0 && errno == ECHILD))
		{
			child_pid = -1;
			return false;
		}
		if (access(sock_path.c_str(), F_OK) == 0)
		{
			bool stop_early = false;
			if (probe_fn(stop_early))
				return true;
			if (stop_early)
				return false;
		}
		usleep((useconds_t)poll_us);
	}
	return false;
}

void reapChildProcess(pid_t &child_pid, int graceful_polls, int term_polls, int poll_us)
{
	if (child_pid <= 0)
		return;
	bool exited = false;
	for (int i = 0; i < graceful_polls; i++)
	{
		int status = 0;
		const pid_t w = waitpid(child_pid, &status, WNOHANG);
		if (w == child_pid || (w < 0 && errno == ECHILD))
		{
			exited = true;
			break;
		}
		usleep((useconds_t)poll_us);
	}
	if (!exited)
	{
		kill(child_pid, SIGTERM);
		for (int i = 0; i < term_polls; i++)
		{
			int status = 0;
			const pid_t w = waitpid(child_pid, &status, WNOHANG);
			if (w == child_pid || (w < 0 && errno == ECHILD))
			{
				exited = true;
				break;
			}
			usleep((useconds_t)poll_us);
		}
	}
	if (!exited)
	{
		kill(child_pid, SIGKILL);
		int status = 0;
		while (waitpid(child_pid, &status, 0) < 0 && errno == EINTR) {}
	}
	child_pid = -1;
}

bool sendUnixJsonRequest(
		const std::string &sock_path,
		const std::string &json_line,
		std::string &resp_hdr,
		std::vector<unsigned char> *bin_out,
		std::string &err_out,
		const char *daemon_name,
		int timeout_sec)
{
	resp_hdr.clear();
	if (bin_out != NULL)
		bin_out->clear();

	const char *dname = daemon_name ? daemon_name : "Neon";
	if (sock_path.empty() || sock_path.size() >= sizeof(((struct sockaddr_un*)0)->sun_path))
	{
		err_out = std::string("Invalid ") + dname + " daemon socket path";
		return false;
	}

#ifdef SOCK_CLOEXEC
	int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
#else
	int fd = socket(AF_UNIX, SOCK_STREAM, 0);
#endif
	if (fd < 0)
	{
		err_out = std::string("socket() failed: ") + std::strerror(errno);
		return false;
	}

	if (timeout_sec > 0)
	{
		struct timeval tv;
		tv.tv_sec = timeout_sec;
		tv.tv_usec = 0;
		setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
		setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
	}

	struct sockaddr_un addr;
	std::memset(&addr, 0, sizeof(addr));
	addr.sun_family = AF_UNIX;
	std::strncpy(addr.sun_path, sock_path.c_str(), sizeof(addr.sun_path) - 1);

	while (connect(fd, (struct sockaddr*)&addr, sizeof(addr)) != 0)
	{
		if (errno == EINTR) continue;
		err_out = std::string("connect() failed: ") + std::strerror(errno);
		close(fd);
		return false;
	}

	size_t sent = 0;
	while (sent < json_line.size())
	{
		ssize_t n = send(fd, json_line.data() + sent, json_line.size() - sent, MSG_NOSIGNAL);
		if (n < 0)
		{
			if (errno == EINTR) continue;
			err_out = std::string("send() failed: ") + std::strerror(errno);
			close(fd);
			return false;
		}
		sent += (size_t)n;
	}

	// Read newline-terminated JSON header plus any trailing binary bytes already received
	std::vector<unsigned char> raw_buf;
	raw_buf.reserve(4096);
	size_t nl_pos = std::string::npos;
	unsigned char tmp[8192];
	while (nl_pos == std::string::npos)
	{
		ssize_t n = recv(fd, tmp, sizeof(tmp), 0);
		if (n < 0)
		{
			if (errno == EINTR) continue;
			err_out = std::string("recv() failed: ") + std::strerror(errno);
			close(fd);
			return false;
		}
		if (n == 0)
			break;
		const size_t prev = raw_buf.size();
		raw_buf.insert(raw_buf.end(), tmp, tmp + n);
		for (size_t i = prev; i < raw_buf.size(); i++)
		{
			if (raw_buf[i] == '\n')
			{
				nl_pos = i;
				break;
			}
		}
	}

	if (nl_pos == std::string::npos)
	{
		resp_hdr.assign(reinterpret_cast<const char*>(raw_buf.data()), raw_buf.size());
		close(fd);
		return true;
	}

	resp_hdr.assign(reinterpret_cast<const char*>(raw_buf.data()), nl_pos);

	long long bin_bytes = 0;
	if (bin_out != NULL && extractJsonIntField(resp_hdr, "bin_bytes", bin_bytes) && bin_bytes > 0)
	{
		const size_t need = (size_t)bin_bytes;
		bin_out->reserve(need);
		const size_t already = raw_buf.size() - (nl_pos + 1);
		if (already > 0)
		{
			const size_t take = std::min(already, need);
			bin_out->insert(bin_out->end(), raw_buf.begin() + (ptrdiff_t)(nl_pos + 1),
			                raw_buf.begin() + (ptrdiff_t)(nl_pos + 1 + take));
		}
		while (bin_out->size() < need)
		{
			const size_t rem = need - bin_out->size();
			ssize_t n = recv(fd, tmp, std::min(sizeof(tmp), rem), 0);
			if (n < 0)
			{
				if (errno == EINTR) continue;
				err_out = std::string("recv() binary payload failed: ") + std::strerror(errno);
				close(fd);
				return false;
			}
			if (n == 0)
			{
				err_out = std::string(dname) + " daemon closed connection before finishing binary payload";
				close(fd);
				return false;
			}
			bin_out->insert(bin_out->end(), tmp, tmp + n);
		}
	}

	close(fd);
	return true;
}

ShmFileCleanupGuard::ShmFileCleanupGuard(const std::string &p)
{
	registerPath(p);
}

ShmFileCleanupGuard::~ShmFileCleanupGuard()
{
	clearAll();
}

void ShmFileCleanupGuard::registerPath(const std::string &p)
{
	if (p.empty())
		return;
	paths.push_back(p);
	installShmSignalHandlers();
	if (p.size() < PATH_MAX)
	{
		for (int i = 0; i < kMaxActiveShmSlots; i++)
		{
			int expected = 0;
			if (g_active_shm_state[i].compare_exchange_strong(expected, 1, std::memory_order_acq_rel))
			{
				std::memcpy(g_active_shm_paths[i], p.c_str(), p.size() + 1);
				g_active_shm_state[i].store(2, std::memory_order_release);
				slots.push_back(i);
				break;
			}
		}
	}
}

void ShmFileCleanupGuard::clearAll()
{
	// Unlink files before releasing signal-handler slots so SIGTERM cannot leak paths in between.
	for (size_t i = 0; i < paths.size(); i++)
	{
		if (!paths[i].empty())
			unlink(paths[i].c_str());
	}
	paths.clear();
	for (size_t i = 0; i < slots.size(); i++)
	{
		const int idx = slots[i];
		g_active_shm_state[idx].store(0, std::memory_order_release);
	}
	slots.clear();
}

} // namespace neon_daemon
