// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
#include "src/blush_daemon.h"
#include "src/neon_env.h"
#include "src/neon_unix_daemon.h"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <iomanip>
#include <iostream>
#include <limits.h>
#include <locale>
#include <regex>
#include <sstream>
#include <sys/un.h>
#include <unistd.h>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

std::atomic<unsigned long long> g_shm_seq(0);

std::vector<std::string> splitShellArgs(const std::string &s)
{
	std::vector<std::string> tokens;
	std::string cur;
	bool in_single = false, in_double = false, escaped = false;
	for (size_t i = 0; i < s.size(); i++)
	{
		char c = s[i];
		if (escaped)
		{
			cur.push_back(c);
			escaped = false;
		}
		else if (c == '\\' && !in_single)
		{
			escaped = true;
		}
		else if (c == '\'' && !in_double)
		{
			in_single = !in_single;
		}
		else if (c == '"' && !in_single)
		{
			in_double = !in_double;
		}
		else if ((c == ' ' || c == '\t' || c == '\n' || c == '\r') && !in_single && !in_double)
		{
			if (!cur.empty())
			{
				tokens.push_back(cur);
				cur.clear();
			}
		}
		else
		{
			cur.push_back(c);
		}
	}
	if (!cur.empty())
		tokens.push_back(cur);
	return tokens;
}

std::string getCurrentWorkingDir()
{
	char cwd[PATH_MAX];
	if (getcwd(cwd, sizeof(cwd)) != NULL)
		return std::string(cwd);
	return ".";
}

bool readFloatBinaryFile(const std::string &path, float *buf, size_t count)
{
	FILE *fp = std::fopen(path.c_str(), "rb");
	if (fp == NULL)
		return false;
	const size_t nread = std::fread(buf, sizeof(float), count, fp);
	std::fclose(fp);
	return (nread == count);
}

bool preallocateFile(const std::string &path, size_t bytes)
{
	int fd = open(path.c_str(), O_CREAT | O_RDWR | O_TRUNC, 0600);
	if (fd < 0)
		return false;
	bool ok = false;
#if defined(__linux__)
	if (posix_fallocate(fd, 0, (off_t)bytes) == 0)
		ok = true;
	else
#endif
	if (ftruncate(fd, (off_t)bytes) == 0)
		ok = true;
	close(fd);
	if (!ok)
		unlink(path.c_str());
	return ok;
}

} // anonymous namespace

BlushDaemonClient& BlushDaemonClient::instance()
{
	static BlushDaemonClient inst;
	return inst;
}

BlushDaemonClient::BlushDaemonClient()
	: active(false), is_owner(false), child_pid(-1), num_workers(1)
{}

BlushDaemonClient::~BlushDaemonClient()
{
	shutdown();
}

bool BlushDaemonClient::startLocal(const std::string &blush_args, int verb)
{
	if (active)
		return true;
	if (neon_env::disableFlag("RELION_BLUSH_NO_DAEMON"))
		return false;

	// Choose /dev/shm if writable, else /tmp (socket path strictly < 108 chars)
	const std::string base_dir = neon_daemon::chooseSocketBaseDir();

	std::ostringstream oss;
	oss << base_dir << "/rblush_" << (unsigned long)getuid() << "_" << (unsigned long)getpid() << ".sock";
	std::string candidate_sock = oss.str();
	if (candidate_sock.size() >= sizeof(((struct sockaddr_un*)0)->sun_path))
		return false;

	unlink(candidate_sock.c_str());

	const std::string exe = neon_daemon::resolveSiblingExecutable("relion_python_blush");
	std::vector<std::string> argv_str;
	argv_str.push_back(exe);
	argv_str.push_back("--daemon");
	argv_str.push_back("--socket");
	argv_str.push_back(candidate_sock);
	argv_str.push_back("--parent-pid");
	argv_str.push_back(std::to_string((long long)getpid()));

	std::vector<std::string> extra = splitShellArgs(blush_args);
	for (size_t i = 0; i < extra.size(); i++)
		argv_str.push_back(extra[i]);

	pid_t pid = -1;
	if (!neon_daemon::spawnDaemonProcess(exe, argv_str, pid))
		return false;

	// Parent: poll until daemon binds socket and answers ping (or exits prematurely)
	sock_path = candidate_sock;
	child_pid = pid;
	is_owner = true;

	const int max_polls = 1200; // up to 60s (allows model download/compile warmup)
	const bool ready = neon_daemon::waitForDaemonReady(
		child_pid, sock_path, max_polls, 50000,
		[this](bool &) { return ping(); });

	if (!ready)
	{
		if (verb > 0)
			std::cerr << " WARNING: Persistent Blush daemon failed to start; falling back to per-iteration Blush invocation." << std::endl;
		shutdown();
		return false;
	}

	active = true;
	if (verb > 0)
		std::cout << " + Started persistent Blush daemon (" << sock_path << ")" << std::endl;
	return true;
}

bool BlushDaemonClient::attach(const std::string &path)
{
	if (path.empty())
		return false;
	if (active && is_owner)
		return true;
	sock_path = path;
	is_owner = false;
	child_pid = -1;
	active = ping();
	return active;
}

void BlushDaemonClient::shutdown()
{
	if (is_owner)
	{
		if (active && !sock_path.empty())
		{
			std::string resp, err;
			neon_daemon::sendUnixJsonRequest(sock_path, "{\"cmd\":\"shutdown\"}\n", resp, NULL, err, "Blush", 5);
		}
		neon_daemon::reapChildProcess(child_pid);
		if (!sock_path.empty())
			unlink(sock_path.c_str());
	}
	active = false;
	is_owner = false;
	sock_path.clear();
}

bool BlushDaemonClient::sendRequest(const std::string &json_line, std::string &resp_line, std::string &err_out)
{
	return neon_daemon::sendUnixJsonRequest(sock_path, json_line, resp_line, NULL, err_out, "Blush");
}

bool BlushDaemonClient::ping()
{
	std::string resp, err;
	if (!neon_daemon::sendUnixJsonRequest(sock_path, "{\"cmd\":\"ping\"}\n", resp, NULL, err, "Blush", 10))
		return false;
	if (!neon_daemon::responseIsOk(resp, err, "Blush"))
		return false;
	num_workers = 1;
	long long v = 0;
	if (neon_daemon::extractJsonIntField(resp, "num_workers", v) && v >= 1 && v <= 64)
		num_workers = (int)v;
	return true;
}

bool BlushDaemonClient::runStarFile(const std::string &star_file, const std::string &blush_args, std::string &err_out)
{
	if (!active)
		return false;
	std::ostringstream oss;
	oss << "{\"cmd\":\"run\""
	    << ",\"star_file\":\"" << neon_daemon::jsonEscape(star_file) << "\""
	    << ",\"cwd\":\"" << neon_daemon::jsonEscape(getCurrentWorkingDir()) << "\""
	    << ",\"args\":\"" << neon_daemon::jsonEscape(blush_args) << "\"}\n";

	std::string resp;
	if (!sendRequest(oss.str(), resp, err_out))
		return false;
	return neon_daemon::responseIsOk(resp, err_out, "Blush");
}

bool BlushDaemonClient::runStarFileWithShmOut(
		const std::string &star_file,
		const std::string &blush_args,
		int ori_size,
		int ref_dim,
		MultidimArray<RFLOAT> &vol_out,
		bool &used_shm_out,
		std::string &err_out)
{
	used_shm_out = false;
	if (!active)
		return false;

	const std::string shm_dir = "/dev/shm";
	std::string p_out;
	size_t out_elems = 0;
	neon_daemon::ShmFileCleanupGuard cleanup;

	if (ref_dim == 3 && ori_size > 0 && !neon_env::flagNonParity("RELION_BLUSH_KEEP_FILES", false)
	    && access(shm_dir.c_str(), W_OK | X_OK) == 0)
	{
		out_elems = (size_t)ori_size * (size_t)ori_size * (size_t)ori_size;
		const size_t out_bytes = out_elems * sizeof(float);
		if (neon_daemon::hasShmSpace(shm_dir, (uint64_t)out_bytes + (64ULL << 20)))
		{
			static std::atomic<unsigned long long> star_seq(0);
			const unsigned long long id = star_seq.fetch_add(1, std::memory_order_relaxed);
			std::ostringstream prefix;
			prefix << shm_dir << "/rblush_so_" << (unsigned long)getuid() << "_" << (long)getpid() << "_" << id << ".bin";
			p_out = prefix.str();
			cleanup.registerPath(p_out);
			if (!preallocateFile(p_out, out_bytes))
			{
				cleanup.clearAll();
				p_out.clear();
			}
		}
	}

	std::ostringstream oss;
	oss.imbue(std::locale::classic());
	oss << "{\"cmd\":\"run\""
	    << ",\"star_file\":\"" << neon_daemon::jsonEscape(star_file) << "\""
	    << ",\"cwd\":\"" << neon_daemon::jsonEscape(getCurrentWorkingDir()) << "\""
	    << ",\"args\":\"" << neon_daemon::jsonEscape(blush_args) << "\"";
	if (!p_out.empty())
		oss << ",\"shm_out_path\":\"" << neon_daemon::jsonEscape(p_out) << "\"";
	oss << "}\n";

	std::string resp;
	if (!sendRequest(oss.str(), resp, err_out))
		return false;
	if (!neon_daemon::responseIsOk(resp, err_out, "Blush"))
		return false;

	if (!p_out.empty())
	{
		std::vector<float> buf_out(out_elems);
		if (!readFloatBinaryFile(p_out, buf_out.data(), out_elems))
		{
			err_out = "Failed reading Blush SHM output volume from " + p_out;
			return false;
		}
		vol_out.resize(ori_size, ori_size, ori_size);
		RFLOAT *dst = MULTIDIM_ARRAY(vol_out);
		const bool use_omp_out = (out_elems > 262144)
#ifdef _OPENMP
			&& !omp_in_parallel()
#endif
			;
		#pragma omp parallel for schedule(static) if(use_omp_out)
		for (size_t n = 0; n < out_elems; n++)
			dst[n] = (RFLOAT)buf_out[n];
		vol_out.setXmippOrigin();
		used_shm_out = true;
	}

	return true;
}

bool BlushDaemonClient::runCompactShm(
		const MultidimArray<Complex> &data,
		const MultidimArray<RFLOAT> &weight,
		MultidimArray<RFLOAT> &vol_out,
		const FileName &fn_out,
		const MultidimArray<RFLOAT> &fsc_halves,
		const MultidimArray<RFLOAT> &tau2,
		int ori_size,
		int r_max,
		RFLOAT padding_factor,
		int ref_dim,
		RFLOAT pixel_size,
		RFLOAT particle_diameter,
		RFLOAT tau2_fudge,
		const std::string &blush_args,
		bool &fatal_err,
		std::string &err_out)
{
	fatal_err = false;
	if (!active || ref_dim != 3)
		return false;
	if (ori_size <= 0 || (ori_size % 2) != 0 || r_max < 0 || !data.sameShape(weight) || STARTINGX(data) != 0)
		return false;
	if (neon_env::flagNonParity("RELION_BLUSH_KEEP_FILES", false))
		return false;

	const std::string shm_dir = "/dev/shm";
	if (access(shm_dir.c_str(), W_OK | X_OK) != 0)
		return false;

	const int padoridim = ROUND(padding_factor * ori_size);
	if (padoridim <= 0 || (padoridim % 2) != 0)
		return false;
	const int r_max_pad = ROUND(padding_factor * r_max);
	const long int max_r2 = (long int)r_max_pad * (long int)r_max_pad;
	const int compact_dim = std::max(2, std::min(2 * (r_max_pad + 1), padoridim));
	const int cx = compact_dim / 2 + 1;
	const size_t compact_elems = (size_t)compact_dim * (size_t)compact_dim * (size_t)cx;
	const size_t compact_bytes = compact_elems * sizeof(float);
	const size_t out_elems = (size_t)ori_size * (size_t)ori_size * (size_t)ori_size;
	const size_t out_bytes = out_elems * sizeof(float);

	// Require 3x compact_bytes + out_bytes + 256 MiB headroom in /dev/shm
	// (inputs are unlinked immediately after Blush loads them into RAM/GPU)
	const uint64_t required_shm = 3ULL * (uint64_t)compact_bytes + (uint64_t)out_bytes + (256ULL << 20);
	if (!neon_daemon::hasShmSpace(shm_dir, required_shm))
		return false;

	// Extract compact float32 real, imag, weight directly from centered BackProjector arrays
	// Matches Projector::decenter(..., max_r2) + windowFourierTransform(..., padoridim) identically.
	std::vector<float> buf_real(compact_elems, 0.0f);
	std::vector<float> buf_imag(compact_elems, 0.0f);
	std::vector<float> buf_weight(compact_elems, 0.0f);

	const long int dz0 = STARTINGZ(data), dz1 = FINISHINGZ(data);
	const long int dy0 = STARTINGY(data), dy1 = FINISHINGY(data);
	const long int dx1 = FINISHINGX(data);
	const bool use_omp = (compact_elems > 262144)
#ifdef _OPENMP
		&& !omp_in_parallel()
#endif
		;

	#pragma omp parallel for schedule(static) if(use_omp)
	for (long int k = 0; k < compact_dim; k++)
	{
		const long int kp = (k < cx) ? k : (k - compact_dim);
		const long int kp2 = kp * kp;
		if (kp2 > max_r2 || kp < dz0 || kp > dz1)
			continue;
		const size_t k_off = (size_t)k * (size_t)compact_dim * (size_t)cx;
		for (long int i = 0; i < compact_dim; i++)
		{
			const long int ip = (i < cx) ? i : (i - compact_dim);
			const long int rem = max_r2 - kp2 - ip * ip;
			if (rem < 0 || ip < dy0 || ip > dy1)
				continue;
			const size_t row_off = k_off + (size_t)i * (size_t)cx;
			const Complex *d_row = &A3D_ELEM(data, kp, ip, 0);
			const RFLOAT *w_row = &A3D_ELEM(weight, kp, ip, 0);
			for (long int j = 0; j < cx && j <= dx1 && j * j <= rem; j++)
			{
				buf_real[row_off + (size_t)j] = (float)d_row[j].real;
				buf_imag[row_off + (size_t)j] = (float)d_row[j].imag;
				buf_weight[row_off + (size_t)j] = (float)w_row[j];
			}
		}
	}

	const unsigned long long seq = g_shm_seq.fetch_add(1, std::memory_order_relaxed);
	std::ostringstream prefix;
	prefix << shm_dir << "/rblush_" << (unsigned long)getuid() << "_" << (unsigned long)getpid() << "_" << seq;
	const std::string p_real = prefix.str() + "_r.bin";
	const std::string p_imag = prefix.str() + "_i.bin";
	const std::string p_weight = prefix.str() + "_w.bin";
	const std::string p_out = prefix.str() + "_o.bin";

	neon_daemon::ShmFileCleanupGuard cleanup;
	cleanup.registerPath(p_real);
	cleanup.registerPath(p_imag);
	cleanup.registerPath(p_weight);
	cleanup.registerPath(p_out);

	if (!neon_daemon::writeFloatBinaryFile(p_real, buf_real.data(), compact_elems) ||
	    !neon_daemon::writeFloatBinaryFile(p_imag, buf_imag.data(), compact_elems) ||
	    !neon_daemon::writeFloatBinaryFile(p_weight, buf_weight.data(), compact_elems) ||
	    !preallocateFile(p_out, out_bytes))
	{
		return false; // Fall back cleanly to standard disk path (prevents ENOSPC TOCTOU)
	}
	// Release host staging memory before daemon GPU/CPU work
	std::vector<float>().swap(buf_real);
	std::vector<float>().swap(buf_imag);
	std::vector<float>().swap(buf_weight);

	// Replicate exact mode / volume_id / half detection from relion_blush/util.py:load_input_data
	const std::string fn_star_equiv = std::string(fn_out) + "_external_reconstruct.star";
	const std::string fn_recons = std::string(fn_out) + "_external_reconstruct.mrc";
	const std::string log_path = fn_recons.substr(0, fn_recons.size() - 4) + ".log";

	int volume_id = 1;
	{
		std::smatch m;
		if (std::regex_search(fn_star_equiv, m, std::regex("class([0-9]{3})")))
			volume_id = std::max(std::stoi(m[1].str()), 0);
		else if (std::regex_search(fn_star_equiv, m, std::regex("body([0-9]{3})")))
			volume_id = std::max(std::stoi(m[1].str()), 0);
	}

	bool doing_half_maps = false;
	int this_half_index = 0;
	int other_half_index = 0;
	if (fn_star_equiv.find("half1") != std::string::npos)
	{
		doing_half_maps = true;
		this_half_index = 1;
		other_half_index = 2;
	}
	else if (fn_star_equiv.find("half2") != std::string::npos)
	{
		doing_half_maps = true;
		this_half_index = 2;
		other_half_index = 1;
	}

	bool any_fsc = false;
	const long int n_spec = XSIZE(tau2);
	for (long int ii = 0; ii < n_spec && ii < XSIZE(fsc_halves); ii++)
	{
		const RFLOAT fv = DIRECT_A1D_ELEM(fsc_halves, ii);
		if (std::isfinite(fv) && fv != 0.)
		{
			any_fsc = true;
			break;
		}
	}

	std::string mode;
	if (doing_half_maps)
		mode = "refine";
	else if (any_fsc)
		mode = "refine_final";
	else
		mode = "classification";

	std::ostringstream req;
	req.imbue(std::locale::classic());
	req << std::setprecision(15);
	const double safe_pad = std::isfinite((double)padding_factor) ? (double)padding_factor : 2.0;
	const double safe_px  = std::isfinite((double)pixel_size) ? (double)pixel_size : 1.0;
	const double safe_dia = std::isfinite((double)particle_diameter) ? (double)particle_diameter : 0.0;
	const double safe_fud = std::isfinite((double)tau2_fudge) ? (double)tau2_fudge : 1.0;
	req << "{\"cmd\":\"run\""
	    << ",\"cwd\":\"" << neon_daemon::jsonEscape(getCurrentWorkingDir()) << "\""
	    << ",\"args\":\"" << neon_daemon::jsonEscape(blush_args) << "\""
	    << ",\"shm_meta\":{"
	    << "\"real_path\":\"" << neon_daemon::jsonEscape(p_real) << "\""
	    << ",\"imag_path\":\"" << neon_daemon::jsonEscape(p_imag) << "\""
	    << ",\"weight_path\":\"" << neon_daemon::jsonEscape(p_weight) << "\""
	    << ",\"out_path\":\"" << neon_daemon::jsonEscape(p_out) << "\""
	    << ",\"compact_dim\":" << compact_dim
	    << ",\"padded_dim\":" << padoridim
	    << ",\"original_size\":" << ori_size
	    << ",\"current_size\":" << (2 * r_max)
	    << ",\"padding\":" << safe_pad
	    << ",\"pixel_size\":" << safe_px
	    << ",\"particle_diameter\":" << safe_dia
	    << ",\"fudge\":" << safe_fud
	    << ",\"output_path\":\"" << neon_daemon::jsonEscape(fn_recons) << "\""
	    << ",\"log_path\":\"" << neon_daemon::jsonEscape(log_path) << "\""
	    << ",\"volume_id\":" << volume_id
	    << ",\"doing_half_maps\":" << (doing_half_maps ? "true" : "false")
	    << ",\"this_half_index\":" << (doing_half_maps ? std::to_string(this_half_index) : "null")
	    << ",\"other_half_index\":" << (doing_half_maps ? std::to_string(other_half_index) : "null")
	    << ",\"mode\":\"" << mode << "\""
	    << ",\"keep_files\":false"
	    << ",\"unlink_inputs\":true"
	    << ",\"tau2_spectra\":[";
	for (long int ii = 0; ii < n_spec; ii++)
	{
		if (ii > 0) req << ",";
		const RFLOAT tv = DIRECT_A1D_ELEM(tau2, ii);
		req << (std::isfinite(tv) ? tv : (RFLOAT)0.);
	}
	req << "],\"fsc_spectra\":[";
	for (long int ii = 0; ii < n_spec; ii++)
	{
		if (ii > 0) req << ",";
		const RFLOAT fv = (ii < XSIZE(fsc_halves)) ? DIRECT_A1D_ELEM(fsc_halves, ii) : (RFLOAT)0.;
		req << (std::isfinite(fv) ? fv : (RFLOAT)0.);
	}
	req << "]}}\n";

	std::string resp;
	if (!sendRequest(req.str(), resp, err_out))
	{
		fatal_err = true;
		return false;
	}
	if (!neon_daemon::responseIsOk(resp, err_out, "Blush"))
	{
		fatal_err = true;
		return false;
	}

	std::vector<float> buf_out(out_elems);
	if (!readFloatBinaryFile(p_out, buf_out.data(), out_elems))
	{
		fatal_err = true;
		err_out = "Failed reading Blush output volume from " + p_out;
		return false;
	}

	vol_out.resize(ori_size, ori_size, ori_size);
	RFLOAT *dst = MULTIDIM_ARRAY(vol_out);
	const bool use_omp_out = (out_elems > 262144)
#ifdef _OPENMP
		&& !omp_in_parallel()
#endif
		;
	#pragma omp parallel for schedule(static) if(use_omp_out)
	for (size_t n = 0; n < out_elems; n++)
		dst[n] = (RFLOAT)buf_out[n];
	vol_out.setXmippOrigin();

	return true;
}
