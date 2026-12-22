// Copyright (C) 2026 Ole Unseld / RELION-5 Neon contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#include <catch2/catch.hpp>
#include <src/pipeline_jobs.h>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <unistd.h>

namespace {

static std::string makeTempStarPath(const std::string &tag)
{
	return "/tmp/relion_warp_test_" + tag + "_" + std::to_string(getpid()) + ".star";
}

static std::string readFileText(const std::string &path)
{
	std::ifstream ifs(path);
	std::ostringstream oss;
	oss << ifs.rdbuf();
	return oss.str();
}

} // namespace

TEST_CASE("Warp MotionCorr single-pass & modular command generation, integer gain flags, and reset-on-read hygiene", "[warp][pipeline]")
{
	RelionJob job;
	job.setTomo(false);
	job.initialise(PROC_MOTIONCORR);
	job.joboptions["input_star_mics"].setString("Import/job001/movies.star");
	job.joboptions["fn_gain_ref"].setString("Movies/gain.mrc");
	job.joboptions["dose_per_frame"].setString("1.277");
	job.joboptions["do_neon_warp"].setString("Yes");
	job.joboptions["do_neon_warp_mask_ctf"].setString("Yes");
	job.joboptions["neon_warp_gpu_ids"].setString("0,1");

	std::string outname = "MotionCorr/job002/";
	std::vector<std::string> cmds;
	std::string final_cmd, err;
	REQUIRE(job.getCommands(outname, cmds, final_cmd, false, 2, err));
	REQUIRE(err.empty());
	REQUIRE(cmds.size() == 1);
	CHECK(cmds[0].find("relion_warp") != std::string::npos);
	CHECK(cmds[0].find("motion-ctf") != std::string::npos);
	CHECK(cmds[0].find("--mask_ctf") != std::string::npos);
	CHECK(cmds[0].find("--gainref Movies/gain.mrc") != std::string::npos);
	CHECK(cmds[0].find("--gain_rot 0") != std::string::npos);
	CHECK(cmds[0].find("--gain_flip 0") != std::string::npos);
	CHECK(cmds[0].find("No rotation") == std::string::npos);
	CHECK(final_cmd.find("mpirun") == std::string::npos);
	CHECK(final_cmd.find("--pipeline_control MotionCorr/job002/") != std::string::npos);

	// Non-zero gain rotation/flip enum mapping
	job.joboptions["gain_rot"].setString("90 degrees (1)");
	job.joboptions["gain_flip"].setString("Flip left to right (2)");
	cmds.clear();
	final_cmd.clear();
	err.clear();
	REQUIRE(job.getCommands(outname, cmds, final_cmd, false, 2, err));
	CHECK(cmds[0].find("--gain_rot 1") != std::string::npos);
	CHECK(cmds[0].find("--gain_flip 2") != std::string::npos);

	// Single-Pass mode with Dual BoxNet + multi-setting sweep + immediate extraction
	job.joboptions["neon_warp_mode"].setString("Single-Pass Motion CTF Pick Extract");
	job.joboptions["neon_warp_picker"].setString("Both BoxNet2 and BoxNet3");
	job.joboptions["neon_warp_pick_presets"].setString("t=0.5,0.7;d=150;m=20");
	job.joboptions["neon_warp_extract_box"].setString("256");
	cmds.clear();
	final_cmd.clear();
	err.clear();
	REQUIRE(job.getCommands(outname, cmds, final_cmd, false, 2, err));
	CHECK(cmds[0].find("preprocess") != std::string::npos);
	CHECK(cmds[0].find("--picker both") != std::string::npos);
	CHECK(cmds[0].find("--presets 't=0.5,0.7;d=150;m=20'") != std::string::npos);
	CHECK(cmds[0].find("--do_extract --box_size 256") != std::string::npos);

	// Reset-on-read hygiene + zero neon_ keys in default job.star
	RelionJob stockDefault;
	stockDefault.setTomo(false);
	stockDefault.initialise(PROC_MOTIONCORR);
	stockDefault.label = "relion.motioncorr.own";
	const std::string fn = makeTempStarPath("mc_stock");
	stockDefault.write(fn);
	CHECK(readFileText(fn).find("neon_") == std::string::npos);
	bool is_cont = false;
	REQUIRE(job.read(fn, is_cont, false));
	CHECK(job.joboptions["do_neon_warp"].getBoolean() == false);
	CHECK(job.joboptions["do_neon_warp_mask_ctf"].getBoolean() == false);
	std::remove(fn.c_str());

	// Tomo-mode guard: no SPA Warp keys registered
	RelionJob tomoMc;
	tomoMc.setTomo(true);
	tomoMc.initialise(PROC_MOTIONCORR);
	CHECK(tomoMc.joboptions.find("do_neon_warp") == tomoMc.joboptions.end());
}

TEST_CASE("Warp CtfFind reuse, standalone fs_ctf, and contaminant-masked CTFFIND chaining", "[warp][pipeline]")
{
	// 1. Zero-cost reuse
	{
		RelionJob job;
		job.setTomo(false);
		job.initialise(PROC_CTFFIND);
		job.joboptions["input_star_mics"].setString("MotionCorr/job002/corrected_micrographs.star");
		job.joboptions["do_neon_warp_reuse"].setString("Yes");
		std::string outname = "CtfFind/job003/";
		std::vector<std::string> cmds;
		std::string final_cmd, err;
		REQUIRE(job.getCommands(outname, cmds, final_cmd, false, 3, err));
		REQUIRE(cmds.size() == 1);
		CHECK(cmds[0].find("relion_warp") != std::string::npos);
		CHECK(cmds[0].find("--reuse_from_warp") != std::string::npos);
	}

	// 2. Mutual exclusion between reuse & standalone fs_ctf, and reuse & mask_ctf
	{
		RelionJob job;
		job.setTomo(false);
		job.initialise(PROC_CTFFIND);
		job.joboptions["input_star_mics"].setString("MotionCorr/job002/corrected_micrographs.star");
		job.joboptions["do_neon_warp_reuse"].setString("Yes");
		job.joboptions["do_neon_warp_ctf"].setString("Yes");
		std::string outname = "CtfFind/job003/";
		std::vector<std::string> cmds;
		std::string final_cmd, err;
		REQUIRE_FALSE(job.getCommands(outname, cmds, final_cmd, false, 3, err));
		CHECK(err.find("Reuse CTF") != std::string::npos);

		job.joboptions["do_neon_warp_ctf"].setString("No");
		job.joboptions["do_neon_warp_mask_ctf"].setString("Yes");
		err.clear();
		REQUIRE_FALSE(job.getCommands(outname, cmds, final_cmd, false, 3, err));
		CHECK(err.find("Mask contaminants") != std::string::npos);
	}

	// 3. Contaminant-masked native CTFFIND (3-step pipeline: no premature --pipeline_control on steps 0 & 1!)
	{
		RelionJob job;
		job.setTomo(false);
		job.initialise(PROC_CTFFIND);
		job.joboptions["input_star_mics"].setString("MotionCorr/job002/corrected_micrographs.star");
		job.joboptions["do_neon_warp_mask_ctf"].setString("Yes");
		job.joboptions["fn_neon_warp_masks"].setString("AutoPick/job004/masks_dir");
		job.joboptions["do_thickness"].setString("Yes");
		std::string outname = "CtfFind/job003/";
		std::vector<std::string> cmds;
		std::string final_cmd, err;
		REQUIRE(job.getCommands(outname, cmds, final_cmd, false, 3, err));
		REQUIRE(cmds.size() == 3);
		CHECK(cmds[0].find("mask-micrographs") != std::string::npos);
		CHECK(cmds[0].find("--mask_dir AutoPick/job004/masks_dir") != std::string::npos);
		CHECK(cmds[0].find("--pipeline_control") == std::string::npos);
		CHECK(cmds[1].find("relion_run_ctffind") != std::string::npos);
		CHECK(cmds[1].find("masked_micrographs.star") != std::string::npos);
		CHECK(cmds[1].find("--do_thickness") != std::string::npos);
		CHECK(cmds[1].find("--thickness_1d 1") != std::string::npos);
		CHECK(cmds[1].find("--pipeline_control") == std::string::npos);
		CHECK(cmds[2].find("ctf-restore") != std::string::npos);
		CHECK(cmds[2].find("--cleanup-masked") != std::string::npos);
		CHECK(cmds[2].find("--pipeline_control CtfFind/job003/") != std::string::npos);
		CHECK(final_cmd.find("RELION_JOB_EXIT_FAILURE") != std::string::npos);
	}

	// 4. Tomo-mode guard for CtfFind
	{
		RelionJob tomoCtf;
		tomoCtf.setTomo(true);
		tomoCtf.initialise(PROC_CTFFIND);
		CHECK(tomoCtf.joboptions.find("do_neon_warp_reuse") == tomoCtf.joboptions.end());
	}
}

TEST_CASE("Warp AutoPick dual BoxNet, Topaz+MaskFilter chaining, Extract movie/mic, and Select mask filter", "[warp][pipeline]")
{
	// AutoPick BoxNet dual engine & Amyloid mutual exclusion
	{
		RelionJob job;
		job.initialise(PROC_AUTOPICK);
		job.joboptions["fn_input_autopick"].setString("CtfFind/job003/micrographs_ctf.star");
		job.joboptions["do_neon_warp_boxnet"].setString("Yes");
		job.joboptions["neon_warp_picker"].setString("Both BoxNet2 and BoxNet3");
		job.joboptions["neon_warp_pick_presets"].setString("t=0.5,0.7;d=150;m=20");
		std::string outname = "AutoPick/job004/";
		std::vector<std::string> cmds;
		std::string final_cmd, err;
		REQUIRE(job.getCommands(outname, cmds, final_cmd, false, 4, err));
		REQUIRE(cmds.size() == 1);
		CHECK(cmds[0].find("relion_warp") != std::string::npos);
		CHECK(cmds[0].find("boxnet") != std::string::npos);
		CHECK(cmds[0].find("--engine both") != std::string::npos);
		CHECK(cmds[0].find("--presets 't=0.5,0.7;d=150;m=20'") != std::string::npos);

		// Mutual exclusion with do_amyloid
		job.joboptions["do_amyloid"].setString("Yes");
		cmds.clear();
		err.clear();
		REQUIRE_FALSE(job.getCommands(outname, cmds, final_cmd, false, 4, err));
		CHECK(err.find("Amyloid") != std::string::npos);
	}

	// AutoPick Topaz + Warp contaminant mask post-filter (no premature --pipeline_control on step 0!)
	{
		RelionJob job;
		job.initialise(PROC_AUTOPICK);
		job.joboptions["fn_input_autopick"].setString("CtfFind/job003/micrographs_ctf.star");
		job.joboptions["do_topaz"].setString("Yes");
		job.joboptions["do_topaz_pick"].setString("Yes");
		job.joboptions["do_neon_warp_mask_filter"].setString("Yes");
		job.joboptions["fn_neon_warp_masks"].setString("AutoPick/job004/masks_dir");
		std::string outname = "AutoPick/job005/";
		std::vector<std::string> cmds;
		std::string final_cmd, err;
		REQUIRE(job.getCommands(outname, cmds, final_cmd, false, 5, err));
		REQUIRE(cmds.size() == 2);
		CHECK(cmds[0].find("relion_autopick") != std::string::npos);
		CHECK(cmds[0].find("--pipeline_control") == std::string::npos);
		CHECK(cmds[1].find("mask-filter") != std::string::npos);
		CHECK(cmds[1].find("--in-place") != std::string::npos);
		CHECK(cmds[1].find("--mask_dir AutoPick/job004/masks_dir") != std::string::npos);
		CHECK(cmds[1].find("--pipeline_control AutoPick/job005/") != std::string::npos);
		CHECK(final_cmd.find("RELION_JOB_EXIT_FAILURE") != std::string::npos);
	}

	// AutoPick Amyloid FOM should NOT append mask-filter
	{
		RelionJob job;
		job.initialise(PROC_AUTOPICK);
		job.joboptions["fn_input_autopick"].setString("CtfFind/job003/micrographs_ctf.star");
		job.joboptions["do_amyloid"].setString("Yes");
		job.joboptions["do_amyloid_fom"].setString("Yes");
		job.joboptions["do_neon_warp_mask_filter"].setString("Yes");
		std::string outname = "AutoPick/job005/";
		std::vector<std::string> cmds;
		std::string final_cmd, err;
		REQUIRE(job.getCommands(outname, cmds, final_cmd, false, 5, err));
		REQUIRE(cmds.size() == 1);
	}

	// Extract movie vs micrograph source selector
	{
		RelionJob job;
		job.initialise(PROC_EXTRACT);
		job.joboptions["star_mics"].setString("CtfFind/job003/micrographs_ctf.star");
		job.joboptions["coords_suffix"].setString("AutoPick/job004/autopick.star");
		job.joboptions["extract_size"].setString("256");
		job.joboptions["do_neon_warp_extract"].setString("Yes");
		job.joboptions["do_neon_warp_flip_phases"].setString("Yes");
		std::string outname = "Extract/job006/";
		std::vector<std::string> cmds;
		std::string final_cmd, err;
		REQUIRE(job.getCommands(outname, cmds, final_cmd, false, 6, err));
		CHECK(cmds[0].find("--source movie") != std::string::npos);
		CHECK(cmds[0].find("--flip_phases") != std::string::npos);

		job.joboptions["neon_warp_extract_source"].setString("Micrograph (fast GPU from averages)");
		cmds.clear();
		REQUIRE(job.getCommands(outname, cmds, final_cmd, false, 6, err));
		CHECK(cmds[0].find("--source micrograph") != std::string::npos);
	}

	// Select Warp mask filter + zero neon_ keys in default job.star across all 5 jobs
	{
		RelionJob job;
		job.initialise(PROC_CLASSSELECT);
		job.joboptions["fn_data"].setString("Extract/job006/particles.star");
		job.joboptions["do_neon_warp_mask_filter"].setString("Yes");
		job.joboptions["fn_neon_warp_masks"].setString("AutoPick/job004/warp_masks.star");
		std::string outname = "Select/job007/";
		std::vector<std::string> cmds;
		std::string final_cmd, err;
		REQUIRE(job.getCommands(outname, cmds, final_cmd, false, 7, err));
		REQUIRE(cmds.size() == 1);
		CHECK(cmds[0].find("mask-filter") != std::string::npos);
		CHECK(cmds[0].find("--masks_star AutoPick/job004/warp_masks.star") != std::string::npos);

		int warp_types[] = {PROC_MOTIONCORR, PROC_CTFFIND, PROC_AUTOPICK, PROC_EXTRACT, PROC_CLASSSELECT};
		for (int pt : warp_types)
		{
			RelionJob defJob;
			defJob.setTomo(false);
			defJob.initialise(pt);
			const std::string fn = makeTempStarPath("def_" + std::to_string(pt));
			defJob.write(fn);
			CHECK(readFileText(fn).find("neon_") == std::string::npos);
			std::remove(fn.c_str());
		}
	}
}
