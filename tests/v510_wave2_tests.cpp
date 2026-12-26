// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
// Permanent Catch2 regression tests for RELION-5 Neon v5.1.0 Wave 2 fixes:
//   - NEON-S2-10: locale-independent neon_env::doubleVal, NEON_ENV_CACHED_DOUBLE, NEON_ENV_CACHED_DISABLE
//   - NEON-S2-07: boolean =true / =false / RELION_STOCK_PARITY=1 parsing via neon_env
//   - NEON-S2-08: src/lbfgs/arithmetic_ansi.h negative integer (-1 -> 0) & parity/compat env gating
//   - NEON-S1-18, NEON-S2-11, NEON-S2-18: QSUB backslash-continued launcher, canonical env forwarding,
//     POSIX single-quoting, and RELION_QSUB_NRTHREADS job.star interop
//   - NEON-S3-01: neon_peer::peerSimdTier() honors RELION_CPU_SIMD=scalar|avx2
//   - NEON-S2-11 / NEON-S2-13(3): neon_env::shellSingleQuote() edge cases and canonical registry

#include "catch2/catch.hpp"

#include "src/neon_env.h"
#include "src/neon_env_registry.h"
#include "src/pipeline_jobs.h"
#include "src/peer_memory.h"
#include "src/metadata_table.h"

#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <unistd.h>

#ifdef _OPENMP
#include <math.h>
#include "src/lbfgs/lbfgs.h"
#include "src/lbfgs/arithmetic_ansi.h"
#endif

namespace
{

struct ScopedWave2Env
{
	std::string name;
	bool had = false;
	std::string old;

	ScopedWave2Env(const char *n, const char *v) : name(n)
	{
		const char *cur = std::getenv(n);
		if (cur != nullptr)
		{
			had = true;
			old = cur;
		}
		if (v != nullptr)
			setenv(n, v, 1);
		else
			unsetenv(n);
		neon_env::invalidateCache();
	}

	~ScopedWave2Env()
	{
		if (had)
			setenv(name.c_str(), old.c_str(), 1);
		else
			unsetenv(name.c_str());
		neon_env::invalidateCache();
	}
};

struct ScopedNumericLocale
{
	std::string saved;
	bool switched_comma_locale = false;

	ScopedNumericLocale()
	{
		const char *cur = std::setlocale(LC_NUMERIC, nullptr);
		saved = (cur != nullptr) ? std::string(cur) : std::string("C");
		const char *candidates[] = {"sv_SE.UTF-8", "sv_SE.utf8", "de_DE.UTF-8", "fr_FR.UTF-8"};
		for (const char *loc : candidates)
		{
			if (std::setlocale(LC_NUMERIC, loc) != nullptr)
			{
				switched_comma_locale = true;
				break;
			}
		}
	}

	~ScopedNumericLocale()
	{
		std::setlocale(LC_NUMERIC, saved.c_str());
	}
};

struct ScopedTempDirW2
{
	std::string path;

	explicit ScopedTempDirW2(const char *prefix)
	{
		std::string tmpl = std::string("/tmp/") + prefix + "_XXXXXX";
		std::vector<char> buf(tmpl.begin(), tmpl.end());
		buf.push_back('\0');
		char *d = ::mkdtemp(buf.data());
		REQUIRE(d != nullptr);
		path = d;
	}

	~ScopedTempDirW2()
	{
		if (!path.empty())
		{
			std::error_code ec;
			std::filesystem::remove_all(path, ec);
		}
	}
};

std::string readTextFileW2(const std::string &path)
{
	std::ifstream ifs(path.c_str());
	std::ostringstream oss;
	oss << ifs.rdbuf();
	return oss.str();
}

// Join POSIX backslash-continued physical lines into logical shell lines for verification.
std::vector<std::string> parseLogicalShellLines(const std::string &script)
{
	std::vector<std::string> logical;
	std::istringstream iss(script);
	std::string line;
	std::string accum;
	bool continuing = false;
	while (std::getline(iss, line))
	{
		if (!line.empty() && line.back() == '\r')
			line.pop_back();
		size_t first_ns = 0;
		while (first_ns < line.size() && (line[first_ns] == ' ' || line[first_ns] == '\t'))
			first_ns++;
		const bool is_comment = (!continuing && first_ns < line.size() && line[first_ns] == '#');
		size_t bs = 0;
		if (!is_comment)
		{
			size_t end = line.size();
			while (end > bs && line[end - 1 - bs] == '\\')
				bs++;
		}
		const bool has_cont = (!is_comment && (bs % 2) == 1);
		if (has_cont)
		{
			accum += line.substr(0, line.size() - 1);
			accum.push_back(' ');
			continuing = true;
		}
		else
		{
			accum += line;
			logical.push_back(accum);
			accum.clear();
			continuing = false;
		}
	}
	if (!accum.empty())
		logical.push_back(accum);
	return logical;
}

double readCachedDoubleHelper(bool parity_default)
{
	return NEON_ENV_CACHED_DOUBLE("RELION_W2_TEST_CACHED_DBL", 2.5, 0.5, 10.0, parity_default);
}

bool readCachedDisableHelper()
{
	return NEON_ENV_CACHED_DISABLE("RELION_W2_TEST_CACHED_DIS");
}

} // anonymous namespace

TEST_CASE("NEON-S2-10: neon_env::doubleVal and NEON_ENV_CACHED_DOUBLE locale immunity, bounds, parity, and epoch invalidation", "[v510][wave2][neon_env]")
{
	ScopedWave2Env clear_sp("RELION_STOCK_PARITY", nullptr);
	ScopedNumericLocale locale_guard;

	// Verify decimal '.' parses cleanly even under comma-decimal LC_NUMERIC (e.g. sv_SE.UTF-8)
	{
		ScopedWave2Env e("RELION_W2_DBL", "1.5");
		CHECK(neon_env::doubleVal("RELION_W2_DBL", 0.25, 0.0, 10.0) == Approx(1.5).margin(1e-12));
	}
	// Whitespace trimming
	{
		ScopedWave2Env e("RELION_W2_DBL", "  \t 3.75 \n ");
		CHECK(neon_env::doubleVal("RELION_W2_DBL", 0.25, 0.0, 10.0) == Approx(3.75).margin(1e-12));
	}
	// Bounds clamping
	{
		ScopedWave2Env e("RELION_W2_DBL", "-5.25");
		CHECK(neon_env::doubleVal("RELION_W2_DBL", 2.0, 0.5, 10.0) == Approx(0.5).margin(1e-12));
	}
	{
		ScopedWave2Env e("RELION_W2_DBL", "42.5");
		CHECK(neon_env::doubleVal("RELION_W2_DBL", 2.0, 0.5, 10.0) == Approx(10.0).margin(1e-12));
	}
	// Invalid / empty / trailing-garbage / comma-decimal / non-finite tokens fall back to default
	for (const char *bad : {"", "   ", "abc", "1.5abc", "1,5", "nan", "inf", "-inf"})
	{
		ScopedWave2Env e("RELION_W2_DBL", bad);
		CHECK(neon_env::doubleVal("RELION_W2_DBL", 4.25, 0.0, 10.0) == Approx(4.25).margin(1e-12));
	}
	// parity_default behavior under RELION_STOCK_PARITY=1
	{
		ScopedWave2Env sp("RELION_STOCK_PARITY", "1");
		ScopedWave2Env e("RELION_W2_DBL", "7.5");
		CHECK(neon_env::doubleVal("RELION_W2_DBL", 2.0, 0.0, 10.0, /*parity_default=*/true) == Approx(2.0).margin(1e-12));
		CHECK(neon_env::doubleVal("RELION_W2_DBL", 2.0, 0.0, 10.0, /*parity_default=*/false) == Approx(7.5).margin(1e-12));
	}

	// NEON_ENV_CACHED_DOUBLE epoch caching & neon_env::invalidateCache()
	{
		ScopedWave2Env e("RELION_W2_TEST_CACHED_DBL", "1.5");
		CHECK(readCachedDoubleHelper(true) == Approx(1.5).margin(1e-12));

		// Mutate env WITHOUT invalidateCache() -> cached value remains 1.5
		setenv("RELION_W2_TEST_CACHED_DBL", "8.25", 1);
		CHECK(readCachedDoubleHelper(true) == Approx(1.5).margin(1e-12));

		// After invalidateCache() -> refreshes immediately to 8.25
		neon_env::invalidateCache();
		CHECK(readCachedDoubleHelper(true) == Approx(8.25).margin(1e-12));

		// RELION_STOCK_PARITY=1 with parity_default=true returns default 2.5 after invalidateCache()
		ScopedWave2Env sp("RELION_STOCK_PARITY", "1");
		CHECK(readCachedDoubleHelper(true) == Approx(2.5).margin(1e-12));
	}

	// NEON_ENV_CACHED_DISABLE epoch caching & =0 / =false / STOCK_PARITY semantics
	{
		ScopedWave2Env e("RELION_W2_TEST_CACHED_DIS", "false");
		CHECK_FALSE(readCachedDisableHelper());

		setenv("RELION_W2_TEST_CACHED_DIS", "true", 1);
		CHECK_FALSE(readCachedDisableHelper()); // still cached until invalidateCache()

		neon_env::invalidateCache();
		CHECK(readCachedDisableHelper());

		setenv("RELION_W2_TEST_CACHED_DIS", "0", 1);
		neon_env::invalidateCache();
		CHECK_FALSE(readCachedDisableHelper());

		ScopedWave2Env sp("RELION_STOCK_PARITY", "1");
		CHECK(readCachedDisableHelper());
	}
}

TEST_CASE("NEON-S2-07: boolean =true/=false tokens and RELION_STOCK_PARITY=1 for SPARSE_PDF_DIR, E2_ALLOW_FP32, and M11_STOCK_RNG", "[v510][wave2][neon_env]")
{
	ScopedWave2Env clear_sp("RELION_STOCK_PARITY", nullptr);

	for (const char *var : {"RELION_SPARSE_PDF_DIR", "RELION_E2_ALLOW_FP32", "RELION_M11_STOCK_RNG"})
	{
		{
			ScopedWave2Env e(var, "true");
			CHECK(neon_env::flag(var, false) == true);
		}
		{
			ScopedWave2Env e(var, "TRUE");
			CHECK(neon_env::flag(var, false) == true);
		}
		{
			ScopedWave2Env e(var, "yes");
			CHECK(neon_env::flag(var, false) == true);
		}
		{
			ScopedWave2Env e(var, "false");
			CHECK(neon_env::flag(var, true) == false);
		}
		{
			ScopedWave2Env e(var, "0");
			CHECK(neon_env::flag(var, true) == false);
		}
	}

	// Under RELION_STOCK_PARITY=1, parity-honoring flags return false even when set to "true"
	{
		ScopedWave2Env sp("RELION_STOCK_PARITY", "1");
		ScopedWave2Env e1("RELION_SPARSE_PDF_DIR", "true");
		ScopedWave2Env e2("RELION_E2_ALLOW_FP32", "true");
		ScopedWave2Env e3("RELION_M11_STOCK_RNG", "true");
		CHECK(neon_env::flag("RELION_SPARSE_PDF_DIR", true) == false);
		CHECK(neon_env::flag("RELION_E2_ALLOW_FP32", false) == false);
		CHECK(neon_env::flag("RELION_M11_STOCK_RNG", false) == false);
		// Non-parity RNG override flag still sees "true" when parsed with flagNonParity
		CHECK(neon_env::flagNonParity("RELION_M11_STOCK_RNG", false) == true);
	}
}

#ifdef _OPENMP
TEST_CASE("NEON-S2-08: lbfgs arithmetic_ansi negative integer (-1 -> 0) and parity/compat env gating", "[v510][wave2][lbfgs]")
{
	CHECK(lbfgs_parse_env_bool("-1", 1) == 0);
	CHECK(lbfgs_parse_env_bool("-42", 1) == 0);
	CHECK(lbfgs_parse_env_bool("0", 1) == 0);
	CHECK(lbfgs_parse_env_bool("false", 1) == 0);
	CHECK(lbfgs_parse_env_bool("off", 1) == 0);
	CHECK(lbfgs_parse_env_bool("1", 0) == 1);
	CHECK(lbfgs_parse_env_bool("true", 0) == 1);
	CHECK(lbfgs_parse_env_bool(" 2 ", 0) == 1);
	CHECK(lbfgs_parse_env_bool("", 1) == 1);
	CHECK(lbfgs_parse_env_bool("   ", 0) == 0);
	CHECK(lbfgs_parse_env_bool("garbage", 1) == 1);

	ScopedWave2Env clear_sp("RELION_STOCK_PARITY", nullptr);
	ScopedWave2Env clear_compat("RELION_TOMO_STOCK_BUG_COMPAT", nullptr);
	ScopedWave2Env clear_cpu("RELION_CPU_LBFGS_OMP", nullptr);
	ScopedWave2Env clear_leg("RELION_LBFGS_OMP", nullptr);
	ScopedWave2Env clear_tomo("RELION_TOMO_ALIGN_GPU_OPT", nullptr);

	lbfgs_ansi_opt_refresh();
	CHECK(lbfgs_ansi_opt_enabled() == 1);

	{
		ScopedWave2Env e("RELION_CPU_LBFGS_OMP", "-1");
		lbfgs_ansi_opt_refresh();
		CHECK(lbfgs_ansi_opt_enabled() == 0);
	}
	{
		ScopedWave2Env e("RELION_TOMO_ALIGN_GPU_OPT", "-1");
		lbfgs_ansi_opt_refresh();
		CHECK(lbfgs_ansi_opt_enabled() == 0);
	}
	{
		ScopedWave2Env e("RELION_CPU_LBFGS_OMP", "1");
		ScopedWave2Env sp("RELION_STOCK_PARITY", "1");
		lbfgs_ansi_opt_refresh();
		CHECK(lbfgs_ansi_opt_enabled() == 0);
	}
	{
		ScopedWave2Env e("RELION_CPU_LBFGS_OMP", "1");
		ScopedWave2Env compat("RELION_TOMO_STOCK_BUG_COMPAT", "1");
		lbfgs_ansi_opt_refresh();
		CHECK(lbfgs_ansi_opt_enabled() == 0);
	}

	// Restore cached state after test
	lbfgs_ansi_opt_refresh();
	CHECK(lbfgs_ansi_opt_enabled() == 1);
}
#endif

TEST_CASE("NEON-S2-11 & NEON-S2-13(3): shellSingleQuote edge cases and canonical registry completeness", "[v510][wave2][qsub]")
{
	CHECK(neon_env::shellSingleQuote("") == "''");
	CHECK(neon_env::shellSingleQuote("/scratch/cache") == "'/scratch/cache'");
	CHECK(neon_env::shellSingleQuote("/scratch/user+1/a b=c~@") == "'/scratch/user+1/a b=c~@'");
	CHECK(neon_env::shellSingleQuote("it's a 'test'") == "'it'\\''s a '\\''test'\\'''");
	CHECK(neon_env::shellSingleQuote("$(id); `whoami` | $HOME") == "'$(id); `whoami` | $HOME'");
	// Control chars (\n, \r, \t) stripped so exported assignment can never inject a second script line
	CHECK(neon_env::shellSingleQuote("safe\nexport EVIL=1\r\t") == "'safeexport EVIL=1'");

	std::size_t count = 0;
	const neon_env::RegistryEntry *entries = neon_env::registryEntries(count);
	REQUIRE(entries != nullptr);
	CHECK(count >= 50);

	auto hasEntry = [&](const char *name) {
		for (std::size_t i = 0; i < count; ++i)
		{
			REQUIRE(entries[i].name != nullptr);
			if (std::strcmp(entries[i].name, name) == 0)
				return true;
		}
		return false;
	};
	CHECK(hasEntry("RELION_STOCK_PARITY"));
	CHECK(hasEntry("RELION_LOCAL_CACHE_DIR"));
	CHECK(hasEntry("RELION_CPU_SIMD"));
	CHECK(hasEntry("RELION_CPU_LBFGS_OMP"));
	CHECK(hasEntry("RELION_TOMO_STOCK_BUG_COMPAT"));
	CHECK(hasEntry("RELION_HELIX_STOCK_BUG_COMPAT"));
}

TEST_CASE("NEON-S1-18, NEON-S2-11 & NEON-S2-18: QSUB backslash-continued launcher, env quoting, and RELION_QSUB_NRTHREADS job.star", "[v510][wave2][qsub]")
{
	ScopedTempDirW2 tmp("relion_w2_qsub");

	// 1. NEON-S1-18 + NEON-S2-11: backslash-continued mpirun template on 2-step job
	//    (relion_warp sequential pre-step + relion_run_ctffind_mpi MPI step)
	const std::string tpl_path = tmp.path + "/qsub.sh";
	const std::string out_script = tmp.path + "/run_submit.script";
	{
		std::ofstream ofs(tpl_path.c_str());
		ofs << "#!/bin/bash\n"
		    << "#SBATCH --ntasks=XXXmpinodesXXX\n"
		    << "#SBATCH --cpus-per-task=XXXthreadsXXX\n"
		    << "mpirun -n XXXmpinodesXXX \\\n"
		    << "    XXXcommandXXX\n";
	}

	{
		ScopedWave2Env env_cache("RELION_LOCAL_CACHE_DIR", "/scratch/user+1/a b=c~@");
		ScopedWave2Env env_sp("RELION_STOCK_PARITY", "1");

		RelionJob job;
		job.setTomo(false);
		job.initialise(PROC_CTFFIND);
		job.joboptions["qsubscript"].setString(tpl_path);
		job.joboptions["nr_mpi"].setString("4");
		job.joboptions["nr_threads"].setString("2");
		job.joboptions["min_dedicated"].setString("1");
		job.joboptions["queuename"].setString("gpu");

		std::vector<std::string> commands = {
			"relion_warp mask-micrographs --i in.star --o CtfFind/job001/",
			"`which relion_run_ctffind_mpi` --i CtfFind/job001/masked.star --o CtfFind/job001/"
		};
		std::string err;
		REQUIRE(job.saveJobSubmissionScript(out_script, "CtfFind/job001/", commands, err));
		CHECK(err.empty());

		const std::string script = readTextFileW2(out_script);
		REQUIRE(!script.empty());

		// Env exports preserve special characters verbatim via POSIX single-quoting and forward RELION_STOCK_PARITY
		const std::string expected_cache_export = "export RELION_LOCAL_CACHE_DIR='/scratch/user+1/a b=c~@'";
		const std::string expected_sp_export = "export RELION_STOCK_PARITY='1'";
		CHECK(script.find(expected_cache_export) != std::string::npos);
		CHECK(script.find(expected_sp_export) != std::string::npos);

		// Exports must appear AFTER #SBATCH directives and BEFORE any command execution
		const std::size_t pos_sbatch = script.rfind("#SBATCH");
		const std::size_t pos_export = script.find(expected_cache_export);
		const std::size_t pos_warp = script.find("relion_warp mask-micrographs");
		const std::size_t pos_mpi = script.find("relion_run_ctffind_mpi");
		REQUIRE(pos_sbatch != std::string::npos);
		REQUIRE(pos_export != std::string::npos);
		REQUIRE(pos_warp != std::string::npos);
		REQUIRE(pos_mpi != std::string::npos);
		CHECK(pos_export > pos_sbatch);
		CHECK(pos_export < pos_warp);
		CHECK(pos_export < pos_mpi);

		// Logical shell command check:
		//  - relion_warp MUST NOT be launched under mpirun
		//  - relion_run_ctffind_mpi MUST be launched under mpirun -n 4
		const std::vector<std::string> logical = parseLogicalShellLines(script);
		bool found_warp = false;
		bool found_ctf_mpi = false;
		for (const std::string &cmd : logical)
		{
			if (cmd.find("relion_warp mask-micrographs") != std::string::npos)
			{
				found_warp = true;
				CHECK(cmd.find("mpirun") == std::string::npos);
			}
			if (cmd.find("relion_run_ctffind_mpi") != std::string::npos)
			{
				found_ctf_mpi = true;
				CHECK(cmd.find("mpirun -n 4") != std::string::npos);
			}
		}
		CHECK(found_warp);
		CHECK(found_ctf_mpi);
	}

	// 2. NEON-S2-18: RELION_QSUB_NRTHREADS=8 must still write nr_threads=8 to job.star,
	//    and omit nr_threads iff value == "1" on Neon-extended jobs (zero Stock 5.1.1 warnings!)
	{
		ScopedWave2Env env_thr("RELION_QSUB_NRTHREADS", "8");

		RelionJob job;
		job.setTomo(false);
		job.initialise(PROC_CTFFIND);
		REQUIRE(job.joboptions["nr_threads"].getString() == "8");

		const std::string star_thr8 = tmp.path + "/ctffind_thr8.star";
		job.write(star_thr8);
		{
			MetaDataTable md;
			md.read(star_thr8, "joboptions_values");
			bool saw_nr_threads = false;
			std::string val;
			FOR_ALL_OBJECTS_IN_METADATA_TABLE(md)
			{
				std::string k;
				md.getValue(EMDL_JOBOPTION_VARIABLE, k);
				if (k == "nr_threads")
				{
					saw_nr_threads = true;
					md.getValue(EMDL_JOBOPTION_VALUE, val);
				}
			}
			CHECK(saw_nr_threads);
			CHECK(val == "8");
		}

		// When explicitly set to 1 (Stock-equivalent value), nr_threads MUST be omitted even while RELION_QSUB_NRTHREADS=8
		job.joboptions["nr_threads"].setString("1");
		const std::string star_thr1 = tmp.path + "/ctffind_thr1.star";
		job.write(star_thr1);
		{
			MetaDataTable md;
			md.read(star_thr1, "joboptions_values");
			bool saw_nr_threads = false;
			FOR_ALL_OBJECTS_IN_METADATA_TABLE(md)
			{
				std::string k;
				md.getValue(EMDL_JOBOPTION_VARIABLE, k);
				if (k == "nr_threads")
					saw_nr_threads = true;
			}
			CHECK_FALSE(saw_nr_threads);
		}
	}
}

TEST_CASE("NEON-S2-15: Warp BoxNet getCommandsAutopickJob emits --only_do_unfinished iff is_continue", "[v510][wave2][autopick][warp]")
{
	RelionJob job;
	job.setTomo(false);
	job.initialise(PROC_AUTOPICK);
	job.joboptions["do_neon_warp_boxnet"].setString("Yes");
	job.joboptions["do_log"].setString("No");
	job.joboptions["do_topaz"].setString("No");
	job.joboptions["do_refs"].setString("No");
	job.joboptions["do_amyloid"].setString("No");
	job.joboptions["continue_manual"].setString("No");
	job.joboptions["fn_input_autopick"].setString("CtfFind/job001/micrographs_ctf.star");
	job.joboptions["other_args"].setString("--extra_test_arg");

	// Fresh run (is_continue == false): MUST NOT include --only_do_unfinished
	{
		job.is_continue = false;
		std::string outdir = "AutoPick/job002/";
		std::vector<std::string> commands;
		std::string final_cmd, err;
		REQUIRE(job.getCommandsAutopickJob(outdir, commands, final_cmd, /*do_makedir=*/false, 2, err));
		CHECK(err.empty());
		REQUIRE(commands.size() == 1);
		CHECK(commands[0].find("relion_warp` boxnet") != std::string::npos);
		CHECK(commands[0].find("--only_do_unfinished") == std::string::npos);
		CHECK(commands[0].find("--extra_test_arg") != std::string::npos);
	}

	// Continue run (is_continue == true): MUST include --only_do_unfinished before other_args
	{
		job.is_continue = true;
		std::string outdir = "AutoPick/job002/";
		std::vector<std::string> commands;
		std::string final_cmd, err;
		REQUIRE(job.getCommandsAutopickJob(outdir, commands, final_cmd, /*do_makedir=*/false, 2, err));
		CHECK(err.empty());
		REQUIRE(commands.size() == 1);
		const std::size_t pos_unfinished = commands[0].find("--only_do_unfinished");
		const std::size_t pos_other = commands[0].find("--extra_test_arg");
		REQUIRE(pos_unfinished != std::string::npos);
		REQUIRE(pos_other != std::string::npos);
		CHECK(pos_unfinished < pos_other);
	}
}

TEST_CASE("NEON-S3-01: neon_peer::peerSimdTier honors RELION_CPU_SIMD=scalar and avx2 overrides", "[v510][wave2][cpu_simd]")
{
#if defined(__linux__) && defined(__x86_64__) && defined(__GNUC__) && !defined(__CUDACC__)
	{
		ScopedWave2Env e("RELION_CPU_SIMD", "scalar");
		CHECK(neon_peer::peerSimdTier() == 0);
	}
	{
		ScopedWave2Env e("RELION_CPU_SIMD", "avx2");
		const int tier = neon_peer::peerSimdTier();
		CHECK(tier >= 0);
		CHECK(tier <= 1);
		__builtin_cpu_init();
		if (__builtin_cpu_supports("avx2"))
			CHECK(tier == 1);
	}
	{
		ScopedWave2Env e("RELION_CPU_SIMD", nullptr);
		const int tier = neon_peer::peerSimdTier();
		CHECK(tier >= 0);
		CHECK(tier <= 2);
	}
#else
	SUCCEED("Non-x86_64 host");
#endif
}
