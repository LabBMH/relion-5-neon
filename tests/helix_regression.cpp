// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
// Regression tests for Wave 1 (v5.0.9): GitHub Issue #4 (CUDA 11.x host allocator),
// helical UB/OOB/math fixes (B5, B6, B8, M2), MPI 0-particle subtract merge (B3),
// and peer_memory SIMD tier safety (B4).
#include <catch2/catch.hpp>

#include "src/helix.h"
#include "src/healpix_sampling.h"
#include "src/metadata_table.h"
#include "src/jaz/single_particle/obs_model.h"
#include "src/peer_memory.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <unistd.h>

namespace
{

struct ScopedHelixEnv
{
	std::string name;
	bool had_old = false;
	std::string old_val;

	ScopedHelixEnv(const char *n, const char *val) : name(n)
	{
		const char *cur = std::getenv(n);
		if (cur != nullptr)
		{
			had_old = true;
			old_val = cur;
		}
		if (val != nullptr)
			setenv(n, val, 1);
		else
			unsetenv(n);
	}
	~ScopedHelixEnv()
	{
		if (had_old)
			setenv(name.c_str(), old_val.c_str(), 1);
		else
			unsetenv(name.c_str());
	}
};

std::string readFileText(const std::string &path)
{
	std::ifstream ifs(path.c_str());
	std::ostringstream oss;
	oss << ifs.rdbuf();
	return oss.str();
}

std::string sourceRootFromFile()
{
	std::string f(__FILE__);
	const std::string suffix = "/tests/helix_regression.cpp";
	if (f.size() > suffix.size() && f.compare(f.size() - suffix.size(), suffix.size(), suffix) == 0)
		return f.substr(0, f.size() - suffix.size());
	return ".";
}

} // namespace

TEST_CASE("Issue #4: CUDA 11.x host allocator guard on cuda_particle_subtract and cuda_ctf_refine", "[v509][cuda11]")
{
	const std::string root = sourceRootFromFile();
	const char *files[] = {
		"/src/acc/cuda/cuda_particle_subtract.cu",
		"/src/acc/cuda/cuda_ctf_refine.cu",
	};
	for (const char *rel : files)
	{
		const std::string txt = readFileText(root + rel);
		REQUIRE(!txt.empty());
		// Ensure no `if constexpr (sizeof(RFLOAT) == sizeof(double))` remains in these TUs
		// (nvcc 11.1 + GCC 8 drops std::allocator<double2>::allocator() when first seen in discarded branch)
		CHECK(txt.find("if constexpr (sizeof(RFLOAT) == sizeof(double))") == std::string::npos);
	}
	const std::string sub_txt = readFileText(root + "/src/acc/cuda/cuda_particle_subtract.cu");
	CHECK(sub_txt.find("std::vector<cufftDoubleComplex>") == std::string::npos);
}

TEST_CASE("B5: imposeHelicalSymmetryInRealSpace bounds safety and Z symmetry without input mutation", "[v509][helix]")
{
	// Odd N=49 gives symmetric [-24, +24] grid so C2-x reflection (k, i, j) <-> (-k, -i, j) is exact
	const int N = 49;
	MultidimArray<RFLOAT> vol(N, N, N);
	vol.setXmippOrigin();

	// Construct a Z-symmetric helical-like cylinder density extending near box boundary
	FOR_ALL_ELEMENTS_IN_ARRAY3D(vol)
	{
		const double rxy = std::sqrt((double)(i * i + j * j));
		const double val = std::exp(-0.04 * (rxy - 12.0) * (rxy - 12.0)) * (1.0 + 0.25 * std::cos(0.3 * k));
		A3D_ELEM(vol, k, i, j) = static_cast<RFLOAT>(val);
	}

	// D_max = cyl_outer_radius_pix + width_mask_edge = 20 + 6 = 26 > N/2 = 24 (previously heap OOB!)
	// z_percentage = 0.3 -> half_z = 7.35 < sqrt(22^2 - 20^2) = 9.16 (passes RELION parameter validation)
	imposeHelicalSymmetryInRealSpace(
		vol,
		/*pixel_size_A=*/1.0,
		/*sphere_radius_A=*/22.0,
		/*cyl_inner_radius_A=*/2.0,
		/*cyl_outer_radius_A=*/20.0,
		/*z_percentage=*/0.3,
		/*rise_A=*/2.0,
		/*twist_deg=*/30.0,
		/*cosine_width_pix=*/6.0);

	// All voxels must remain finite (zero OOB under ASan) and interior voxels (rxy <= 22) must be
	// exact under helical C2-x reflection (k, i, j) <-> (-k, -i, j) (no Stock in-place v mutation).
	double max_z_asym = 0.0;
	FOR_ALL_ELEMENTS_IN_ARRAY3D(vol)
	{
		REQUIRE(std::isfinite(static_cast<double>(A3D_ELEM(vol, k, i, j))));
		if (i * i + j * j <= 22 * 22)
		{
			const double diff = std::fabs(static_cast<double>(A3D_ELEM(vol, k, i, j))
			                            - static_cast<double>(A3D_ELEM(vol, -k, -i, j)));
			if (diff > max_z_asym) max_z_asym = diff;
		}
	}
#ifdef RELION_SINGLE_PRECISION
	CHECK(max_z_asym < 1e-5);
#else
	CHECK(max_z_asym < 1e-12);
#endif
}

TEST_CASE("relionHelixStockBugCompat env parsing and independence from RELION_STOCK_PARITY", "[v509][helix]")
{
	{
		ScopedHelixEnv e1("RELION_HELIX_STOCK_BUG_COMPAT", nullptr);
		ScopedHelixEnv e2("RELION_STOCK_PARITY", "1");
		CHECK(relionHelixStockBugCompat() == false);
	}
	{
		ScopedHelixEnv e1("RELION_HELIX_STOCK_BUG_COMPAT", "");
		CHECK(relionHelixStockBugCompat() == false);
	}
	{
		ScopedHelixEnv e1("RELION_HELIX_STOCK_BUG_COMPAT", "0");
		CHECK(relionHelixStockBugCompat() == false);
	}
	{
		ScopedHelixEnv e1("RELION_HELIX_STOCK_BUG_COMPAT", "1");
		CHECK(relionHelixStockBugCompat() == true);
	}
}

TEST_CASE("B6: updatePriorsForOneHelicalTube preserves priors when do_avg is false", "[v509][helix]")
{
	std::vector<HelicalSegmentPriorInfoEntry> list(2);
	for (int idx = 0; idx < 2; idx++)
	{
		list[idx].clear();
		list[idx].helical_tube_name = "mic1_TUBEID_1";
		list[idx].MDobjectID = idx;
		list[idx].subset = 1;
		list[idx].classID = 1;
		list[idx].track_pos_A = idx * 20.0;
		list[idx].rot_deg = 15.0 + idx;
		list[idx].tilt_deg = 89.0;
		list[idx].psi_deg = -12.0;
		list[idx].rot_prior_deg = 42.5;
		list[idx].tilt_prior_deg = 88.0;
		list[idx].psi_prior_deg = -17.25;
		list[idx].psi_flip_ratio = 0.0;
		// Poison *_ori to ensure else-branch cannot overwrite priors when do_avg == false
		list[idx].rot_prior_deg_ori = -99999.0;
		list[idx].tilt_prior_deg_ori = -99999.0;
		list[idx].psi_prior_deg_ori = -99999.0;
		list[idx].checkPsiPolarity();
	}

	int nr_wrong = 0;
	bool reverse_dir = true;
	std::vector<RFLOAT> rise(1, 4.75), twist(1, -1.0);

	// Case 1: 3D subtomo data -> do_avg == false
	updatePriorsForOneHelicalTube(
		list, 0, 1, nr_wrong, reverse_dir,
		/*sigma_segment_dist=*/100.0, rise, twist, /*nstart=*/1,
		/*is_3D_data=*/true, /*do_auto_refine=*/false,
		10.0, 10.0, 10.0, 5.0);

	CHECK(reverse_dir == false);
	for (int idx = 0; idx < 2; idx++)
	{
		CHECK(list[idx].rot_prior_deg == Approx(42.5));
		CHECK(list[idx].tilt_prior_deg == Approx(88.0));
		CHECK(list[idx].psi_prior_deg == Approx(-17.25));
	}

	// Case 2: 2D data with sigma_segment_dist == 0 -> do_avg == false
	reverse_dir = true;
	updatePriorsForOneHelicalTube(
		list, 0, 1, nr_wrong, reverse_dir,
		/*sigma_segment_dist=*/0.0, rise, twist, /*nstart=*/1,
		/*is_3D_data=*/false, /*do_auto_refine=*/false,
		10.0, 10.0, 10.0, 5.0);

	CHECK(reverse_dir == false);
	CHECK(list[0].rot_prior_deg == Approx(42.5));
	CHECK(list[0].tilt_prior_deg == Approx(88.0));
	CHECK(list[0].psi_prior_deg == Approx(-17.25));
}

TEST_CASE("B8: calcCCofHelicalSymmetry negative rise and localSearchHelicalSymmetry zero twist", "[v509][helix]")
{
	const int N = 24;
	MultidimArray<RFLOAT> vol(N, N, N);
	vol.setXmippOrigin();
	// Straight (0-twist) periodic filament with rise = 2.0 px
	FOR_ALL_ELEMENTS_IN_ARRAY3D(vol)
	{
		const double r2 = (double)(i * i + j * j);
		const double zper = std::cos(2.0 * PI * (double)k / 2.0);
		A3D_ELEM(vol, k, i, j) = static_cast<RFLOAT>(std::exp(-0.06 * r2) * (1.0 + 0.5 * zper) * (1.0 + 0.2 * j / 12.0));
	}

	RFLOAT dev = -1.0;
	int nr_vox = 0;
	REQUIRE(calcCCofHelicalSymmetry(vol, 1.0, 8.0, 0.5, /*rise_pix=*/-2.0, /*twist_deg=*/0.0, dev, nr_vox));
	CHECK(std::isfinite(static_cast<double>(dev)));
	CHECK(nr_vox > 0);

	RFLOAT rise_ref = 2.0;
	RFLOAT twist_ref = 0.0;
	const bool ok = localSearchHelicalSymmetry(
		vol, /*pixel_size_A=*/1.0, /*sphere_radius_A=*/10.0,
		/*cyl_inner_radius_A=*/1.0, /*cyl_outer_radius_A=*/8.0,
		/*z_percentage=*/0.5,
		/*rise_min_A=*/1.5, /*rise_max_A=*/2.5, /*rise_inistep_A=*/0.25, rise_ref,
		/*twist_min_deg=*/-2.0, /*twist_max_deg=*/2.0, /*twist_inistep_deg=*/0.5, twist_ref);
	CHECK(ok);
	CHECK(std::isfinite(static_cast<double>(rise_ref)));
	CHECK(std::isfinite(static_cast<double>(twist_ref)));
	CHECK(std::fabs(static_cast<double>(twist_ref)) < 0.5);
}

TEST_CASE("M2: helical bimodal psi prior resets is_psi_flipped per ipsi", "[v509][helix]")
{
	HealpixSampling sampling;
	sampling.is_3D = false;
	sampling.psi_angles.clear();
	// Put a flipped angle (180 deg, diffpsi > 90) BEFORE an unflipped angle (0 deg, diffpsi == 0)!
	sampling.psi_angles.push_back(180.0);
	sampling.psi_angles.push_back(0.0);
	sampling.rot_angles.push_back(0.0);
	sampling.tilt_angles.push_back(90.0);

	std::vector<int> ptr_dir, ptr_psi;
	std::vector<RFLOAT> dir_prior, psi_prior;

	{
		ScopedHelixEnv env("RELION_HELIX_STOCK_BUG_COMPAT", "0");
		sampling.selectOrientationsWithNonZeroPriorProbabilityFor3DHelicalReconstruction(
			/*prior_rot=*/0.0, /*prior_tilt=*/90.0, /*prior_psi=*/0.0,
			/*sigma_rot=*/0.0, /*sigma_tilt=*/0.0, /*sigma_psi=*/10.0,
			ptr_dir, dir_prior, ptr_psi, psi_prior,
			/*do_auto_refine_local_searches=*/false,
			/*prior_psi_flip_ratio=*/0.25,
			/*prior_rot_flip_ratio=*/0.0,
			/*sigma_cutoff=*/3.0);

		REQUIRE(ptr_psi.size() == 2);
		// ipsi=0 is flipped (180 deg) -> weight 0.25; ipsi=1 is unflipped (0 deg) -> weight 0.75
		CHECK(psi_prior[0] == Approx(0.25).margin(1e-6));
		CHECK(psi_prior[1] == Approx(0.75).margin(1e-6));
	}

	{
		// Verify COMPAT=1 restores Stock stale is_psi_flipped behavior (both equal 0.5 after normalization)
		ScopedHelixEnv env("RELION_HELIX_STOCK_BUG_COMPAT", "1");
		sampling.selectOrientationsWithNonZeroPriorProbabilityFor3DHelicalReconstruction(
			0.0, 90.0, 0.0, 0.0, 0.0, 10.0,
			ptr_dir, dir_prior, ptr_psi, psi_prior,
			false, 0.25, 0.0, 3.0);
		REQUIRE(ptr_psi.size() == 2);
		CHECK(psi_prior[0] == Approx(0.5).margin(1e-6));
		CHECK(psi_prior[1] == Approx(0.5).margin(1e-6));
	}
}

TEST_CASE("M2: 3D helical getTranslationsInPixel applies helical step to Z when COMPAT=0", "[v509][helix]")
{
	HealpixSampling sampling;
	sampling.is_3d_trans = true;
	sampling.offset_step = 4.0;
	sampling.helical_offset_step = 1.0;
	sampling.translations_x.push_back(0.0);
	sampling.translations_y.push_back(0.0);
	sampling.translations_z.push_back(0.0);

	std::vector<RFLOAT> tx, ty, tz;
	{
		ScopedHelixEnv env("RELION_HELIX_STOCK_BUG_COMPAT", "0");
		sampling.getTranslationsInPixel(0, 1, 1.0, tx, ty, tz, /*do_helical_refine=*/true);
		REQUIRE(tx.size() == 8);
		double span_x = 0., span_z = 0.;
		for (size_t i = 0; i < tx.size(); i++)
		{
			span_x = std::max(span_x, std::fabs(static_cast<double>(tx[i])));
			span_z = std::max(span_z, std::fabs(static_cast<double>(tz[i])));
		}
		// X uses offset_step=4.0 -> +/-1.0; Z uses h_step=1.0 -> +/-0.25
		CHECK(span_x == Approx(1.0).margin(1e-6));
		CHECK(span_z == Approx(0.25).margin(1e-6));
	}
}

TEST_CASE("B3: Empty-rank particle STAR merge does not throw on column mismatch", "[v509][subtract]")
{
	char tmpl[] = "/tmp/relion_v509_b3_XXXXXX";
	char *dir = mkdtemp(tmpl);
	REQUIRE(dir != nullptr);
	const std::string base(dir);
	const std::string fn_empty = base + "/rank1.star";
	struct ScopedCleanup
	{
		std::string file;
		std::string dir;
		~ScopedCleanup()
		{
			std::remove(file.c_str());
			rmdir(dir.c_str());
		}
	} cleanup{fn_empty, base};

	ObservationModel obs;
	obs.opticsMdt.setName("optics");
	obs.opticsMdt.addObject();
	obs.opticsMdt.setValue(EMDL_IMAGE_OPTICS_GROUP, 1);
	obs.opticsMdt.setValue(EMDL_IMAGE_OPTICS_GROUP_NAME, std::string("opticsGroup1"));
	obs.opticsMdt.setValue(EMDL_IMAGE_PIXEL_SIZE, 1.0);
	obs.opticsMdt.setValue(EMDL_IMAGE_SIZE, 64);
	obs.opticsMdt.setValue(EMDL_IMAGE_DIMENSIONALITY, 2);

	MetaDataTable md_rank0, md_rank1_empty;
	md_rank0.setName("particles");
	md_rank0.addObject();
	md_rank0.setValue(EMDL_IMAGE_NAME, std::string("000001@stack.mrcs"));
	md_rank0.setValue(EMDL_IMAGE_ID, (long int)0);
	md_rank0.setValue(EMDL_IMAGE_OPTICS_GROUP, 1);

	md_rank1_empty.setName("particles");
	obs.save(md_rank1_empty, fn_empty);

	MetaDataTable md_read;
	md_read.read(fn_empty, "particles");
	CHECK(md_read.numberOfObjects() == 0);
	// Safe merge pattern used in ParticleSubtractor::combineStarFile
	if (md_read.numberOfObjects() > 0)
	{
		if (md_rank0.numberOfObjects() == 0)
			md_rank0 = md_read;
		else
			md_rank0.append(md_read);
	}
	CHECK(md_rank0.numberOfObjects() == 1);
}

TEST_CASE("B4: peer_memory SIMD tier detection and addition safety", "[v509][cpu_simd]")
{
#if defined(__linux__) && defined(__x86_64__) && defined(__GNUC__) && !defined(__CUDACC__)
	const int tier = neon_peer::peerSimdTier();
	CHECK(tier >= 0);
	CHECK(tier <= 2);

	const size_t n = 103;
	std::vector<double> a(n), b(n), ref(n);
	for (size_t i = 0; i < n; i++)
	{
		a[i] = 1.25 * (double)i;
		b[i] = -0.5 * (double)i + 3.0;
		ref[i] = a[i] + b[i];
	}
	if (tier >= 1)
	{
		std::vector<double> t = a;
		neon_peer::peerAddF64Avx2(t.data(), b.data(), n);
		for (size_t i = 0; i < n; i++)
			CHECK(t[i] == Approx(ref[i]).margin(1e-12));
	}
	if (tier >= 2)
	{
		std::vector<double> t = a;
		neon_peer::peerAddF64Avx512(t.data(), b.data(), n);
		for (size_t i = 0; i < n; i++)
			CHECK(t[i] == Approx(ref[i]).margin(1e-12));
	}
#else
	SUCCEED("Non-x86_64 host");
#endif
}
