// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
#ifndef TOPAZ_DAEMON_H_
#define TOPAZ_DAEMON_H_

#include <cstdint>
#include <string>
#include <vector>
#include <sys/types.h>
#include "src/filename.h"

struct TopazPick
{
	double x;
	double y;
	double score;
};

class TopazDaemonClient
{
public:
	TopazDaemonClient();
	~TopazDaemonClient();

	TopazDaemonClient(const TopazDaemonClient&) = delete;
	TopazDaemonClient& operator=(const TopazDaemonClient&) = delete;

	// Start a persistent Topaz extraction daemon owned by this client instance.
	// device_id < 0 forces CPU (never silently hijacks GPU 0).
	// Never overwrites CUDA_VISIBLE_DEVICES when passing -d <logical_idx>.
	// Returns false cleanly if disabled (RELION_TOPAZ_NO_DAEMON=1) or startup fails.
	bool start(
			const std::string &topaz_exe,
			int device_id,
			const std::string &model_name,
			const std::string &extra_args = "",
			int num_threads = 0,
			int ranks_on_gpu = 1,
			int verb = 0);

	// Cleanly shut down this daemon and unlink its Unix socket.
	void shutdown();

	// Shut down all active TopazDaemonClient instances in this process
	// (call explicitly before exit() / MPI_Abort()).
	static void shutdownAll();

	bool isActive() const { return active; }
	const std::string& socketPath() const { return sock_path; }
	int deviceId() const { return dev_id; }

	// Extract particle/filament coordinates from a preprocessed float32 micrograph array
	// (row-major height x width) via /dev/shm (with /tmp fallback).
	// Input SHM file is unlinked immediately by the daemon (and guarded on error).
	bool extractFromBuffer(
			const float *data,
			int height,
			int width,
			int radius,
			double threshold,
			double up_scale,
			bool do_filaments,
			int filaments_length,
			const std::string &model_override,
			std::vector<TopazPick> &picks_out,
			std::string &err_out);

	static bool envFlagTrue(const char *name);
	static bool hasShmSpace(const std::string &dir, uint64_t required_bytes);

	// Atomically write RELION coordinate STAR file via temp+rename (zero partial writes on NAS).
	static bool writeCoordsStarAtomic(const FileName &fn_pick, const std::vector<TopazPick> &picks);

private:
	bool sendRequest(
			const std::string &json_line,
			std::string &resp_hdr,
			std::vector<unsigned char> *bin_out,
			std::string &err_out);
	bool ping(bool require_extra_args_v2 = false, bool *incompatible_out = NULL);

	bool active;
	pid_t child_pid;
	int dev_id;
	std::string sock_path;
};

#endif // TOPAZ_DAEMON_H_
