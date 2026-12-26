// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
// Shared RAII test helpers for RELION-5 Neon Catch2 regression suites.
#ifndef RELION_TESTS_TEST_HELPERS_H_
#define RELION_TESTS_TEST_HELPERS_H_

#include "src/neon_env.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <unistd.h>

namespace neon_test
{

// RAII environment variable override that restores the prior value on scope exit
// and invalidates neon_env's epoch cache on both entry and exit.
struct ScopedEnv
{
	std::string name;
	bool had = false;
	std::string old;

	explicit ScopedEnv(const char *n) : name(n)
	{
		const char *cur = std::getenv(n);
		if (cur != nullptr)
		{
			had = true;
			old = cur;
		}
	}

	ScopedEnv(const char *n, const char *v) : ScopedEnv(n)
	{
		set(v);
	}

	ScopedEnv(const ScopedEnv &) = delete;
	ScopedEnv &operator=(const ScopedEnv &) = delete;

	void set(const char *v) const
	{
		if (v != nullptr)
			::setenv(name.c_str(), v, 1);
		else
			::unsetenv(name.c_str());
		neon_env::invalidateCache();
	}

	~ScopedEnv()
	{
		if (had)
			::setenv(name.c_str(), old.c_str(), 1);
		else
			::unsetenv(name.c_str());
		neon_env::invalidateCache();
	}
};

// RAII temporary directory guard.
// - If constructed with an absolute path (starting with '/'), recreates that exact directory.
// - Otherwise treats the argument as a prefix and creates a unique mkdtemp() directory under $TMPDIR or /tmp.
// Recursively removes the directory on scope exit.
struct TempDirGuard
{
	std::string path;

	explicit TempDirGuard(std::string spec)
	{
		if (!spec.empty() && spec[0] == '/')
		{
			path = std::move(spec);
			std::error_code ec;
			std::filesystem::remove_all(path, ec);
			std::filesystem::create_directories(path, ec);
		}
		else
		{
			const char *tmp_base = std::getenv("TMPDIR");
			if (tmp_base == nullptr || tmp_base[0] == '\0')
				tmp_base = "/tmp";
			std::string tmpl = std::string(tmp_base) + "/" + spec + "_XXXXXX";
			std::vector<char> buf(tmpl.begin(), tmpl.end());
			buf.push_back('\0');
			char *d = ::mkdtemp(buf.data());
			if (d == nullptr)
				throw std::runtime_error("mkdtemp failed for prefix: " + spec);
			path = d;
		}
	}

	TempDirGuard(const TempDirGuard &) = delete;
	TempDirGuard &operator=(const TempDirGuard &) = delete;

	~TempDirGuard()
	{
		if (!path.empty())
		{
			std::error_code ec;
			std::filesystem::remove_all(path, ec);
		}
	}
};

inline std::string readFileText(const std::string &path)
{
	std::ifstream ifs(path.c_str());
	std::ostringstream oss;
	oss << ifs.rdbuf();
	return oss.str();
}

} // namespace neon_test

#endif // RELION_TESTS_TEST_HELPERS_H_
