// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
#ifndef NEON_UNIX_DAEMON_H_
#define NEON_UNIX_DAEMON_H_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <sys/types.h>
#include <vector>

namespace neon_daemon {

// Escape a string for safe inclusion inside a JSON string literal.
std::string jsonEscape(const std::string &s);

// Check whether a JSON response line reports "status":"ok" and not "status":"error".
bool responseIsOk(const std::string &resp_line, std::string &err_out, const char *daemon_name);

// Extract an integer field value ("key": <int>) from a JSON object string.
bool extractJsonIntField(const std::string &json, const std::string &key, long long &val_out);

// Check whether filesystem backing `dir` has strictly more than `required_bytes` free.
bool hasShmSpace(const std::string &dir, uint64_t required_bytes);

// Return "/dev/shm" if writable and searchable, otherwise "/tmp".
std::string chooseSocketBaseDir();

// Resolve an executable next to /proc/self/exe when `exe_name` contains no '/'.
std::string resolveSiblingExecutable(const std::string &exe_name);

// Write a contiguous float32 array to `path` (mode 0600, EINTR-safe, unlinked on error).
bool writeFloatBinaryFile(const std::string &path, const float *buf, size_t count);

// Spawn a daemon process via posix_spawnp, redirecting stdin to /dev/null and closing
// all inherited file descriptors >= 3 (preserving environ verbatim).
bool spawnDaemonProcess(const std::string &exe, const std::vector<std::string> &argv_str, pid_t &pid_out);

// Poll until the spawned daemon binds `sock_path` and `probe_fn` returns true.
// Returns false if the child exits early, `probe_fn` sets `stop_early = true`, or timeout expires.
bool waitForDaemonReady(
		pid_t &child_pid,
		const std::string &sock_path,
		int max_polls,
		int poll_us,
		const std::function<bool(bool &stop_early)> &probe_fn);

// Reap a daemon child process: wait gracefully, then SIGTERM, then SIGKILL.
void reapChildProcess(pid_t &child_pid, int graceful_polls = 100, int term_polls = 50, int poll_us = 50000);

// Connect to an AF_UNIX stream socket, send a JSON request line, and read a newline-terminated
// JSON response header (plus an optional binary payload sized by "bin_bytes" when bin_out != NULL).
// If timeout_sec > 0, applies SO_SNDTIMEO / SO_RCVTIMEO.
bool sendUnixJsonRequest(
		const std::string &sock_path,
		const std::string &json_line,
		std::string &resp_hdr,
		std::vector<unsigned char> *bin_out,
		std::string &err_out,
		const char *daemon_name,
		int timeout_sec = 0);

// Async-signal-safe RAII cleanup guard for /dev/shm temporary files.
// Installs SIGTERM/SIGINT handlers (preserving SIG_IGN and chaining previous handlers)
// so staged shared-memory blobs are unlinked on unexpected termination.
class ShmFileCleanupGuard
{
public:
	ShmFileCleanupGuard() = default;
	explicit ShmFileCleanupGuard(const std::string &p);
	~ShmFileCleanupGuard();

	ShmFileCleanupGuard(const ShmFileCleanupGuard&) = delete;
	ShmFileCleanupGuard& operator=(const ShmFileCleanupGuard&) = delete;

	void registerPath(const std::string &p);
	void clearAll();

private:
	std::vector<std::string> paths;
	std::vector<int> slots;
};

} // namespace neon_daemon

#endif // NEON_UNIX_DAEMON_H_
