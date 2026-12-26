// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
#include "src/topaz_daemon.h"
#include "src/neon_env.h"
#include "src/neon_unix_daemon.h"
#include "src/metadata_table.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <locale>
#include <mutex>
#include <sstream>
#include <sys/un.h>
#include <unistd.h>
#include <vector>

namespace {

std::atomic<unsigned long long> g_topaz_seq(0);
std::mutex g_registry_mu;
std::vector<TopazDaemonClient*> g_active_clients;

void registerClient(TopazDaemonClient *c)
{
	std::lock_guard<std::mutex> lk(g_registry_mu);
	if (std::find(g_active_clients.begin(), g_active_clients.end(), c) == g_active_clients.end())
		g_active_clients.push_back(c);
}

void unregisterClient(TopazDaemonClient *c)
{
	std::lock_guard<std::mutex> lk(g_registry_mu);
	auto it = std::find(g_active_clients.begin(), g_active_clients.end(), c);
	if (it != g_active_clients.end())
		g_active_clients.erase(it);
}

} // anonymous namespace

bool TopazDaemonClient::envFlagTrue(const char *name)
{
	return neon_env::disableFlag(name);
}

bool TopazDaemonClient::hasShmSpace(const std::string &dir, uint64_t required_bytes)
{
	return neon_daemon::hasShmSpace(dir, required_bytes);
}

TopazDaemonClient::TopazDaemonClient()
	: active(false), child_pid(-1), dev_id(-1)
{}

TopazDaemonClient::~TopazDaemonClient()
{
	shutdown();
}

void TopazDaemonClient::shutdownAll()
{
	std::vector<TopazDaemonClient*> snapshot;
	{
		std::lock_guard<std::mutex> lk(g_registry_mu);
		snapshot = g_active_clients;
	}
	for (size_t i = 0; i < snapshot.size(); i++)
	{
		if (snapshot[i] != NULL)
			snapshot[i]->shutdown();
	}
}

bool TopazDaemonClient::start(
		const std::string &topaz_exe,
		int device_id,
		const std::string &model_name,
		const std::string &extra_args,
		int num_threads,
		int ranks_on_gpu,
		int verb)
{
	if (active)
		return true;
	if (envFlagTrue("RELION_TOPAZ_NO_DAEMON"))
		return false;

	// Choose /dev/shm if writable, else /tmp (socket path strictly < 108 chars)
	const std::string base_dir = neon_daemon::chooseSocketBaseDir();

	const unsigned long long seq = g_topaz_seq.fetch_add(1, std::memory_order_relaxed);
	std::ostringstream oss;
	if (device_id >= 0)
		oss << base_dir << "/rtopaz_" << (unsigned long)getuid() << "_" << (unsigned long)getpid()
		    << "_g" << device_id << "_" << seq << ".sock";
	else
		oss << base_dir << "/rtopaz_" << (unsigned long)getuid() << "_" << (unsigned long)getpid()
		    << "_cpu_" << seq << ".sock";

	std::string candidate_sock = oss.str();
	if (candidate_sock.size() >= sizeof(((struct sockaddr_un*)0)->sun_path))
		return false;

	unlink(candidate_sock.c_str());

	const std::string exe = neon_daemon::resolveSiblingExecutable(
		topaz_exe.empty() ? std::string("relion_python_topaz") : topaz_exe);
	std::vector<std::string> argv_str;
	argv_str.push_back(exe);
	argv_str.push_back("--daemon");
	argv_str.push_back("--socket");
	argv_str.push_back(candidate_sock);
	argv_str.push_back("--parent-pid");
	argv_str.push_back(std::to_string((long long)getpid()));
	argv_str.push_back("-d");
	argv_str.push_back(std::to_string(device_id));
	if (!model_name.empty())
	{
		argv_str.push_back("-m");
		argv_str.push_back(model_name);
	}
	if (num_threads != 0)
	{
		argv_str.push_back("-j");
		argv_str.push_back(std::to_string(num_threads));
	}
	if (ranks_on_gpu > 1)
	{
		argv_str.push_back("--ranks-on-gpu");
		argv_str.push_back(std::to_string(ranks_on_gpu));
	}
	const bool has_extra_args = (extra_args.find_first_not_of(" \t\r\n") != std::string::npos);
	if (has_extra_args)
	{
		// Pass as a single --extra-args=<value> token so Python argparse never misinterprets
		// values beginning with -p/-m/-d/-j/--batch-size as options of main().
		argv_str.push_back("--extra-args=" + extra_args);
	}

	pid_t pid = -1;
	if (!neon_daemon::spawnDaemonProcess(exe, argv_str, pid))
		return false;

	sock_path = candidate_sock;
	child_pid = pid;
	dev_id = device_id;
	registerClient(this);

	// Wait up to 60s for Python/PyTorch/Numba/model preload warmup
	const int max_polls = 1200;
	bool incompatible = false;
	const bool ready = neon_daemon::waitForDaemonReady(
		child_pid, sock_path, max_polls, 50000,
		[this, has_extra_args, &incompatible](bool &stop_early) {
			if (ping(has_extra_args, &incompatible))
				return true;
			if (incompatible)
				stop_early = true;
			return false;
		});

	if (!ready)
	{
		if (incompatible && !sock_path.empty())
		{
			std::string r, e;
			neon_daemon::sendUnixJsonRequest(sock_path, "{\"cmd\":\"shutdown\"}\n", r, NULL, e, "Topaz", 5);
		}
		if (verb > 0)
		{
			if (incompatible)
				std::cerr << " WARNING: Installed Topaz daemon does not advertise extra_args_v2 support for --topaz_args;"
				          << " falling back to per-micrograph Topaz invocation." << std::endl;
			else
				std::cerr << " WARNING: Persistent Topaz daemon failed to start on device " << device_id
				          << "; falling back to per-micrograph Topaz invocation." << std::endl;
		}
		shutdown();
		return false;
	}

	active = true;
	if (verb > 0)
	{
		if (device_id >= 0)
			std::cout << " + Started persistent Topaz daemon on GPU " << device_id << " (" << sock_path << ")" << std::endl;
		else
			std::cout << " + Started persistent Topaz daemon on CPU (" << sock_path << ")" << std::endl;
	}
	return true;
}

void TopazDaemonClient::shutdown()
{
	unregisterClient(this);
	if (active && !sock_path.empty())
	{
		std::string resp, err;
		neon_daemon::sendUnixJsonRequest(sock_path, "{\"cmd\":\"shutdown\"}\n", resp, NULL, err, "Topaz", 5);
	}
	neon_daemon::reapChildProcess(child_pid);
	if (!sock_path.empty())
		unlink(sock_path.c_str());
	active = false;
	dev_id = -1;
	sock_path.clear();
}

bool TopazDaemonClient::sendRequest(
		const std::string &json_line,
		std::string &resp_hdr,
		std::vector<unsigned char> *bin_out,
		std::string &err_out)
{
	return neon_daemon::sendUnixJsonRequest(sock_path, json_line, resp_hdr, bin_out, err_out, "Topaz");
}

bool TopazDaemonClient::ping(bool require_extra_args_v2, bool *incompatible_out)
{
	if (incompatible_out != NULL)
		*incompatible_out = false;
	std::string resp, err;
	if (!neon_daemon::sendUnixJsonRequest(sock_path, "{\"cmd\":\"ping\"}\n", resp, NULL, err, "Topaz", 10))
		return false;
	if (!neon_daemon::responseIsOk(resp, err, "Topaz"))
		return false;
	if (require_extra_args_v2)
	{
		const bool has_v2 =
			(resp.find("\"extra_args_v2\":true") != std::string::npos ||
			 resp.find("\"extra_args_v2\": true") != std::string::npos);
		if (!has_v2)
		{
			if (incompatible_out != NULL)
				*incompatible_out = true;
			return false;
		}
	}
	return true;
}

bool TopazDaemonClient::extractFromBuffer(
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
		std::string &err_out)
{
	picks_out.clear();
	if (!active)
	{
		err_out = "Topaz daemon is not active";
		return false;
	}
	if (data == NULL || height <= 0 || width <= 0)
	{
		err_out = "Invalid input micrograph buffer";
		return false;
	}

	const size_t count = (size_t)height * (size_t)width;
	const uint64_t bytes = (uint64_t)count * sizeof(float);

	// Prefer /dev/shm with headroom; cleanly fall back to /tmp if tight/unavailable
	std::string stage_dir;
	if (access("/dev/shm", W_OK | X_OK) == 0 && hasShmSpace("/dev/shm", bytes + (128ULL << 20)))
		stage_dir = "/dev/shm";
	else
		stage_dir = "/tmp";

	const unsigned long long seq = g_topaz_seq.fetch_add(1, std::memory_order_relaxed);
	std::ostringstream pss;
	pss << stage_dir << "/rtopaz_in_" << (unsigned long)getuid() << "_" << (unsigned long)getpid() << "_" << seq << ".bin";
	const std::string shm_path = pss.str();

	neon_daemon::ShmFileCleanupGuard guard(shm_path);
	if (!neon_daemon::writeFloatBinaryFile(shm_path, data, count))
	{
		err_out = "Failed writing staged float32 buffer to " + shm_path;
		return false;
	}

	std::ostringstream req;
	req.imbue(std::locale::classic());
	req << std::setprecision(15);
	const double safe_thresh = std::isfinite(threshold) ? threshold : 0.0;
	const double safe_upscale = (std::isfinite(up_scale) && up_scale > 0.0) ? up_scale : 1.0;
	req << "{\"cmd\":\"extract\""
	    << ",\"shm_path\":\"" << neon_daemon::jsonEscape(shm_path) << "\""
	    << ",\"height\":" << height
	    << ",\"width\":" << width
	    << ",\"unlink_input\":true"
	    << ",\"radius\":" << radius
	    << ",\"threshold\":" << safe_thresh
	    << ",\"up_scale\":" << safe_upscale
	    << ",\"down_scale\":1"
	    << ",\"do_filaments\":" << (do_filaments ? "true" : "false")
	    << ",\"filaments_length\":" << filaments_length
	    << ",\"binary\":true";
	if (!model_override.empty())
		req << ",\"model\":\"" << neon_daemon::jsonEscape(model_override) << "\"";
	req << "}\n";

	std::string resp_hdr;
	std::vector<unsigned char> bin_payload;
	if (!sendRequest(req.str(), resp_hdr, &bin_payload, err_out))
		return false;
	if (!neon_daemon::responseIsOk(resp_hdr, err_out, "Topaz"))
		return false;

	long long n_picks = 0;
	if (!neon_daemon::extractJsonIntField(resp_hdr, "n", n_picks) || n_picks < 0)
	{
		err_out = "Malformed Topaz daemon response header: " + resp_hdr;
		return false;
	}

	const size_t expected_bytes = (size_t)n_picks * 3 * sizeof(double);
	if (bin_payload.size() != expected_bytes)
	{
		err_out = "Topaz daemon binary payload size mismatch";
		return false;
	}

	picks_out.resize((size_t)n_picks);
	if (n_picks > 0)
	{
		const double *vals = reinterpret_cast<const double*>(bin_payload.data());
		for (size_t i = 0; i < (size_t)n_picks; i++)
		{
			picks_out[i].x = vals[3 * i + 0];
			picks_out[i].y = vals[3 * i + 1];
			picks_out[i].score = vals[3 * i + 2];
		}
	}
	return true;
}

bool TopazDaemonClient::writeCoordsStarAtomic(const FileName &fn_pick, const std::vector<TopazPick> &picks)
{
	if (picks.empty())
		return true;

	MetaDataTable MDout;
	for (size_t i = 0; i < picks.size(); i++)
	{
		MDout.addObject();
		MDout.setValue(EMDL_IMAGE_COORD_X, (RFLOAT)picks[i].x);
		MDout.setValue(EMDL_IMAGE_COORD_Y, (RFLOAT)picks[i].y);
		MDout.setValue(EMDL_PARTICLE_AUTOPICK_FOM, (RFLOAT)picks[i].score);
		MDout.setValue(EMDL_PARTICLE_CLASS, 0);
		MDout.setValue(EMDL_ORIENT_PSI, (RFLOAT)0.0);
	}

	const unsigned long long seq = g_topaz_seq.fetch_add(1, std::memory_order_relaxed);
	std::ostringstream tss;
	tss << fn_pick << ".tmp." << (unsigned long)getpid() << "." << seq;
	const FileName fn_tmp(tss.str());

	try
	{
		MDout.write(fn_tmp);
	}
	catch (...)
	{
		unlink(fn_tmp.c_str());
		return false;
	}

	if (rename(fn_tmp.c_str(), fn_pick.c_str()) != 0)
	{
		unlink(fn_tmp.c_str());
		return false;
	}
	return true;
}
