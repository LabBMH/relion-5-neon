// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
// Permanent Catch2 regression tests for RELION-5 Neon v5.1.1 GUI & pipeline_jobs hardening:
//   GUI-H1  : MultiBody dual-mode (SPA vs Tomo) job.star round-trip parity
//   GUI-H2  : CtffindRunner::resolveCtffindExecutable() LMB placeholder auto-discovery & parity
//   GUI-H3  : Contaminant-masked CTFFIND passes --only_do_unfinished to relion_warp mask-micrographs
//   GUI-H4  : RelionJob::prepareFinalCommand() POSIX single-quoting of job_env_vars
//   GUI-H7  : MotionCorr rejects !do_own_motioncor && do_own_motioncor_gpu explicitly
//   GUI-H8  : neon_env_registry "blush" category completeness (AUTO_BENCH, ARGS)
//   GUI-H9  : shellSingleQuote safety on parentheses/spaces/metacharacters
//   GUI-H11 : AutoPick rejects do_neon_warp_boxnet && do_neon_warp_mask_filter explicitly

#include <catch2/catch.hpp>

#include "src/ctffind_runner.h"
#include "src/neon_env.h"
#include "src/neon_env_registry.h"
#include "src/pipeline_jobs.h"
#include "tests/test_helpers.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace
{

static void writeExecutableStub(const std::string &path)
{
	std::ofstream ofs(path.c_str());
	REQUIRE(ofs.good());
	ofs << "#!/bin/sh\necho 'CTFFIND version 5.0.2'\n";
	ofs.close();
	REQUIRE(chmod(path.c_str(), 0755) == 0);
}

} // namespace

TEST_CASE("GUI-H1: MultiBody SPA vs Tomo job.star dual-mode schema and round-trip", "[gui][v511]")
{
	neon_test::TempDirGuard tmp("relion_v511_gui_h1_mb");
	const std::string &tmpdir = tmp.path;

	RelionJob spa_mb;
	spa_mb.setTomo(false);
	spa_mb.initialise(PROC_MULTIBODY);
	CHECK(spa_mb.joboptions.find("do_auto_scratch") != spa_mb.joboptions.end());
	CHECK(spa_mb.is_tomo == false);
	spa_mb.write(tmpdir + "/spa_");

	RelionJob tomo_mb;
	tomo_mb.setTomo(true);
	tomo_mb.initialise(PROC_MULTIBODY);
	CHECK(tomo_mb.joboptions.find("do_auto_scratch") == tomo_mb.joboptions.end());
	CHECK(tomo_mb.is_tomo == true);
	tomo_mb.write(tmpdir + "/tomo_");

	RelionJob read_spa;
	bool is_cont = false;
	REQUIRE(read_spa.read(tmpdir + "/spa_job.star", is_cont, true));
	CHECK(read_spa.type == PROC_MULTIBODY);
	CHECK(read_spa.is_tomo == false);
	CHECK(read_spa.joboptions.find("do_auto_scratch") != read_spa.joboptions.end());

	RelionJob read_tomo;
	is_cont = false;
	REQUIRE(read_tomo.read(tmpdir + "/tomo_job.star", is_cont, true));
	CHECK(read_tomo.type == PROC_MULTIBODY);
	CHECK(read_tomo.is_tomo == true);
	CHECK(read_tomo.joboptions.find("do_auto_scratch") == read_tomo.joboptions.end());
}

TEST_CASE("GUI-H2: CtffindRunner auto-discovers bundled ctffind5_neon from LMB default placeholder", "[gui][v511]")
{
	neon_test::TempDirGuard tmp("relion_v511_gui_h2_ctf");
	const std::string &tmpdir = tmp.path;
	std::string fake_ctffind5 = tmpdir + "/ctffind5_neon";
	writeExecutableStub(fake_ctffind5);

	std::string custom_env_exe = tmpdir + "/my_custom_ctffind";
	writeExecutableStub(custom_env_exe);

	const char *old_path = std::getenv("PATH");
	std::string new_path = tmpdir + (old_path ? (std::string(":") + old_path) : "");

	// Only run placeholder fallback assertions when /public/EM/ctffind/ctffind.exe does not exist on host
	struct stat st;
	if (stat(DEFAULTCTFFINDLOCATION, &st) != 0)
	{
		SECTION("Falls through from missing DEFAULTCTFFINDLOCATION to ctffind5_neon on PATH")
		{
			neon_test::ScopedEnv e_parity("RELION_STOCK_PARITY", nullptr);
			neon_test::ScopedEnv e_ctf("RELION_CTFFIND_EXECUTABLE", nullptr);
			neon_test::ScopedEnv e_path("PATH", new_path.c_str());

			CtffindRunner runner;
			runner.do_only_join_results = false;
			runner.fn_ctffind_exe = DEFAULTCTFFINDLOCATION;
			REQUIRE_NOTHROW(runner.resolveCtffindExecutable());
			CHECK(runner.fn_ctffind_exe != DEFAULTCTFFINDLOCATION);
			CHECK(runner.fn_ctffind_exe.find("ctffind5") != std::string::npos);
		}

		SECTION("Honors RELION_CTFFIND_EXECUTABLE when GUI passes DEFAULTCTFFINDLOCATION")
		{
			neon_test::ScopedEnv e_parity("RELION_STOCK_PARITY", nullptr);
			neon_test::ScopedEnv e_ctf("RELION_CTFFIND_EXECUTABLE", custom_env_exe.c_str());
			neon_test::ScopedEnv e_path("PATH", new_path.c_str());

			CtffindRunner runner;
			runner.do_only_join_results = false;
			runner.fn_ctffind_exe = DEFAULTCTFFINDLOCATION;
			REQUIRE_NOTHROW(runner.resolveCtffindExecutable());
			CHECK(runner.fn_ctffind_exe == custom_env_exe);
		}

		SECTION("Strict fail-fast preserved under RELION_STOCK_PARITY=1")
		{
			neon_test::ScopedEnv e_parity("RELION_STOCK_PARITY", "1");
			neon_test::ScopedEnv e_ctf("RELION_CTFFIND_EXECUTABLE", nullptr);
			neon_test::ScopedEnv e_path("PATH", new_path.c_str());

			CtffindRunner runner;
			runner.do_only_join_results = false;
			runner.fn_ctffind_exe = DEFAULTCTFFINDLOCATION;
			CHECK_THROWS_AS(runner.resolveCtffindExecutable(), RelionError);
		}
	}

	SECTION("Strict fail-fast preserved for custom non-existent user path")
	{
		neon_test::ScopedEnv e_parity("RELION_STOCK_PARITY", nullptr);
		neon_test::ScopedEnv e_path("PATH", new_path.c_str());

		CtffindRunner runner;
		runner.do_only_join_results = false;
		runner.fn_ctffind_exe = "/nonexistent/custom/ctffind_user_exe";
		CHECK_THROWS_AS(runner.resolveCtffindExecutable(), RelionError);
	}
}

TEST_CASE("GUI-H3: Contaminant-masked CTFFIND passes --only_do_unfinished on Continue", "[gui][v511]")
{
	RelionJob job;
	job.setTomo(false);
	job.initialise(PROC_CTFFIND);
	job.joboptions["input_star_mics"].setString("MotionCorr/job002/corrected_micrographs.star");
	job.joboptions["do_neon_warp_mask_ctf"].setString("Yes");

	std::string outname = "CtfFind/job003/";
	std::vector<std::string> cmds;
	std::string final_cmd, err;

	job.is_continue = false;
	REQUIRE(job.getCommands(outname, cmds, final_cmd, false, 3, err));
	REQUIRE(err.empty());
	REQUIRE(cmds.size() == 3);
	CHECK(cmds[0].find("mask-micrographs") != std::string::npos);
	CHECK(cmds[0].find("--only_do_unfinished") == std::string::npos);

	cmds.clear();
	final_cmd.clear();
	err.clear();
	job.is_continue = true;
	REQUIRE(job.getCommands(outname, cmds, final_cmd, false, 3, err));
	REQUIRE(err.empty());
	REQUIRE(cmds.size() == 3);
	CHECK(cmds[0].find("mask-micrographs") != std::string::npos);
	CHECK(cmds[0].find("--only_do_unfinished") != std::string::npos);
	CHECK(cmds[1].find("--only_do_unfinished") != std::string::npos);
}

TEST_CASE("GUI-H4: Local multi-step job_env_vars uses POSIX single quoting", "[gui][v511]")
{
	RelionJob job;
	job.setTomo(false);
	job.initialise(PROC_EXTERNAL);
	job.joboptions["do_queue"].setString("No");
	job.job_env_vars["RELION_EXTERNAL_RECONSTRUCT_EXECUTABLE"] = "/opt/my+tool~1/bin@host/run=1 $(touch /tmp/pwn)";

	std::string outname = "External/job010/";
	std::vector<std::string> cmds;
	cmds.push_back("echo step1");
	std::string final_cmd, err;
	REQUIRE(job.prepareFinalCommand(outname, cmds, final_cmd, false, err));
	REQUIRE(err.empty());

	const std::string expected_frag =
		"env RELION_EXTERNAL_RECONSTRUCT_EXECUTABLE='/opt/my+tool~1/bin@host/run=1 $(touch /tmp/pwn)' ";
	CHECK(final_cmd.find(expected_frag) != std::string::npos);
}

TEST_CASE("GUI-H7: MotionCorr rejects do_own_motioncor=No with do_own_motioncor_gpu=Yes", "[gui][v511]")
{
	RelionJob job;
	job.setTomo(false);
	job.initialise(PROC_MOTIONCORR);
	job.joboptions["input_star_mics"].setString("Import/job001/movies.star");
	job.joboptions["do_own_motioncor"].setString("No");
	job.joboptions["do_own_motioncor_gpu"].setString("Yes");

	std::string outname = "MotionCorr/job002/";
	std::vector<std::string> cmds;
	std::string final_cmd, err;
	CHECK_FALSE(job.getCommands(outname, cmds, final_cmd, false, 2, err));
	CHECK(err.find("Use RELION's own implementation") != std::string::npos);

	// Enabling do_own_motioncor succeeds and emits --gpu
	job.joboptions["do_own_motioncor"].setString("Yes");
	cmds.clear();
	final_cmd.clear();
	err.clear();
	REQUIRE(job.getCommands(outname, cmds, final_cmd, false, 2, err));
	CHECK(err.empty());
	REQUIRE(cmds.size() == 1);
	CHECK(cmds[0].find("--use_own") != std::string::npos);
	CHECK(cmds[0].find("--gpu") != std::string::npos);
}

TEST_CASE("GUI-H8: neon_env_registry blush category includes AUTO_BENCH and ARGS", "[gui][v511]")
{
	std::size_t count = 0;
	const neon_env::RegistryEntry *reg = neon_env::registryEntries(count);
	bool found_auto_bench = false;
	bool found_args = false;
	std::size_t user_facing_count = 0;
	std::size_t internal_count = 0;
	const neon_env::RegistryEntry *fd2_entry = nullptr;
	const neon_env::RegistryEntry *parity_entry = nullptr;
	for (std::size_t i = 0; i < count; i++)
	{
		if (reg[i].user_facing)
			user_facing_count++;
		else
			internal_count++;
		if (std::strcmp(reg[i].name, "RELION_FD2_FINE") == 0)
			fd2_entry = &reg[i];
		if (std::strcmp(reg[i].name, "RELION_STOCK_PARITY") == 0)
			parity_entry = &reg[i];
		if (std::strcmp(reg[i].category, "blush") == 0)
		{
			if (std::strcmp(reg[i].name, "RELION_BLUSH_AUTO_BENCH") == 0) found_auto_bench = true;
			if (std::strcmp(reg[i].name, "RELION_BLUSH_ARGS") == 0) found_args = true;
		}
	}
	CHECK(found_auto_bench);
	CHECK(found_args);
	CHECK(user_facing_count >= 45);
	CHECK(user_facing_count <= 70);
	CHECK(internal_count >= 90);
	REQUIRE(parity_entry != nullptr);
	CHECK(parity_entry->user_facing);
	CHECK(neon_env::isVisibleInSettings(*parity_entry));

	REQUIRE(fd2_entry != nullptr);
	CHECK_FALSE(fd2_entry->user_facing);
	{
		neon_test::ScopedEnv unset_fd2("RELION_FD2_FINE", nullptr);
		CHECK_FALSE(neon_env::isVisibleInSettings(*fd2_entry));
	}
	{
		neon_test::ScopedEnv set_fd2("RELION_FD2_FINE", "0");
		CHECK(neon_env::isVisibleInSettings(*fd2_entry));
	}
}

TEST_CASE("GUI-H9: shellSingleQuote safely wraps parentheses, spaces, and single quotes", "[gui][v511]")
{
	CHECK(neon_env::shellSingleQuote("Micrographs/mic_(1).mrc") == "'Micrographs/mic_(1).mrc'");
	CHECK(neon_env::shellSingleQuote("dir with spaces/a'b.mrc") == "'dir with spaces/a'\\''b.mrc'");
	CHECK(neon_env::shellSingleQuote("ok\n$(evil)") == "'ok$(evil)'");
}

TEST_CASE("GUI-H11: AutoPick rejects do_neon_warp_boxnet=Yes with do_neon_warp_mask_filter=Yes", "[gui][v511]")
{
	RelionJob job;
	job.setTomo(false);
	job.initialise(PROC_AUTOPICK);
	job.joboptions["fn_input_autopick"].setString("CtfFind/job003/micrographs_ctf.star");
	job.joboptions["do_log"].setString("No");
	job.joboptions["do_neon_warp_boxnet"].setString("Yes");
	job.joboptions["do_neon_warp_mask_filter"].setString("Yes");
	job.joboptions["fn_neon_warp_masks"].setString("WarpMasks/warp_masks.star");

	std::string outname = "AutoPick/job004/";
	std::vector<std::string> cmds;
	std::string final_cmd, err;
	CHECK_FALSE(job.getCommands(outname, cmds, final_cmd, false, 4, err));
	CHECK(err.find("Mask exclusion distance") != std::string::npos);

	// Disabling mask filter lets Warp BoxNet succeed cleanly
	job.joboptions["do_neon_warp_mask_filter"].setString("No");
	cmds.clear();
	final_cmd.clear();
	err.clear();
	REQUIRE(job.getCommands(outname, cmds, final_cmd, false, 4, err));
	CHECK(err.empty());
	REQUIRE(cmds.size() == 1);
	CHECK(cmds[0].find("relion_warp") != std::string::npos);
	CHECK(cmds[0].find("boxnet") != std::string::npos);
}
