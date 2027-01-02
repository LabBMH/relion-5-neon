// SPDX-License-Identifier: GPL-2.0-or-later
// Modified 2026 by RELION-5 Neon contributors (LabBMH).
// Multi-body host-memory compact body-mask storage and iterative overlap recomputation unit tests.
#include <catch2/catch.hpp>

#include "src/image.h"
#include "src/metadata_table.h"
#include "src/ml_model.h"
#include "tests/test_helpers.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace
{
	using neon_test::TempDirGuard;

	struct CompactBodyMasksGuard
	{
		bool prev;
		explicit CompactBodyMasksGuard(bool value) : prev(MlModel::compact_body_masks)
		{
			MlModel::compact_body_masks = value;
		}
		~CompactBodyMasksGuard()
		{
			MlModel::compact_body_masks = prev;
		}
	};

	void requireBitExact(const MultidimArray<RFLOAT> &a, const MultidimArray<RFLOAT> &b)
	{
		REQUIRE(a.sameShape(b));
		REQUIRE(STARTINGZ(a) == STARTINGZ(b));
		REQUIRE(STARTINGY(a) == STARTINGY(b));
		REQUIRE(STARTINGX(a) == STARTINGX(b));
		REQUIRE(MULTIDIM_SIZE(a) == MULTIDIM_SIZE(b));
		if (MULTIDIM_SIZE(a) > 0)
		{
			REQUIRE(std::memcmp(MULTIDIM_ARRAY(a), MULTIDIM_ARRAY(b),
			                    MULTIDIM_SIZE(a) * sizeof(RFLOAT)) == 0);
		}
	}

	MultidimArray<RFLOAT> makeZeroGrid(long int zdim, long int ydim, long int xdim)
	{
		MultidimArray<RFLOAT> m;
		m.initZeros(zdim, ydim, xdim);
		m.setXmippOrigin();
		return m;
	}

	void initSingleMaskModel(MlModel &model, const MultidimArray<RFLOAT> &mask)
	{
		model.clear();
		model.nr_bodies = 1;
		model.masks_bodies.resize(1);
		model.masks_bodies[0] = mask;
		model.mask_kind.assign(1, 0);
		model.masks_bodies_f.resize(1);
		model.mask_recipe_i.assign(1, -1);
		model.mask_recipe_o.assign(1, -1);
		model.masks_bodies_ref.resize(1);
	}

	// Build a smooth spherical mask in [0, 1] with float-exact values (as read from float MRC files).
	MultidimArray<RFLOAT> makeSoftSphereMask(long int dim, double cz, double cy, double cx,
	                                         double r_inner, double r_outer)
	{
		MultidimArray<RFLOAT> m = makeZeroGrid(dim, dim, dim);
		FOR_ALL_ELEMENTS_IN_ARRAY3D(m)
		{
			const double dz = (double)k - cz;
			const double dy = (double)i - cy;
			const double dx = (double)j - cx;
			const double r = std::sqrt(dz * dz + dy * dy + dx * dx);
			float val = 0.0f;
			if (r <= r_inner)
				val = 1.0f;
			else if (r < r_outer)
			{
				const double t = (r - r_inner) / (r_outer - r_inner);
				val = static_cast<float>(0.5 * (1.0 + std::cos(3.14159265358979323846 * t)));
			}
			A3D_ELEM(m, k, i, j) = static_cast<RFLOAT>(val);
		}
		return m;
	}
}

TEST_CASE("Multibody host mem: compactBodyMask and floatBodyMask bit-exact roundtrips", "[multibody_host_mem]")
{
	const long int D = 16;

	SECTION("Clean sparse mask compacts to bounding box and promotes to float")
	{
		MultidimArray<RFLOAT> orig = makeZeroGrid(D, D, D);
		for (long int k = -2; k <= 3; k++)
			for (long int i = -1; i <= 2; i++)
				for (long int j = 0; j <= 4; j++)
					A3D_ELEM(orig, k, i, j) = static_cast<RFLOAT>(static_cast<float>(0.125 * (double)((k + 3) + (i + 2) + (j + 1))));

		MlModel model;
		initSingleMaskModel(model, orig);
		const double orig_bytes = model.bodyMaskBytes();

		model.compactBodyMask(model.masks_bodies[0]);
		REQUIRE(model.bodyMaskIsCompact(0));
		REQUIRE(ZSIZE(model.masks_bodies[0]) == 6);
		REQUIRE(YSIZE(model.masks_bodies[0]) == 4);
		REQUIRE(XSIZE(model.masks_bodies[0]) == 5);
		REQUIRE(STARTINGZ(model.masks_bodies[0]) == -2);
		REQUIRE(STARTINGY(model.masks_bodies[0]) == -1);
		REQUIRE(STARTINGX(model.masks_bodies[0]) == 0);

		MultidimArray<RFLOAT> scratch;
		requireBitExact(model.bodyMaskFull(0, scratch), orig);

		const bool promoted = model.floatBodyMask(0);
		if (sizeof(RFLOAT) > sizeof(float))
		{
			REQUIRE(promoted);
			REQUIRE(model.bodyMaskKind(0) == 1);
			REQUIRE(NZYXSIZE(model.masks_bodies[0]) == 0);
			REQUIRE(MULTIDIM_SIZE(model.masks_bodies[0]) == 0);
			REQUIRE(MULTIDIM_ARRAY(model.masks_bodies[0]) == nullptr);
			REQUIRE(MULTIDIM_SIZE(model.masks_bodies_f[0]) == 6 * 4 * 5);
			REQUIRE(model.bodyMaskBytes() < orig_bytes / 10.0);
		}
		else
		{
			REQUIRE_FALSE(promoted);
			REQUIRE(model.bodyMaskKind(0) == 0);
		}
		requireBitExact(model.bodyMaskFull(0, scratch), orig);

		model.clear();
		REQUIRE(model.body_mask_full_zdim == 0);
		REQUIRE(model.body_mask_full_ydim == 0);
		REQUIRE(model.body_mask_full_xdim == 0);
		REQUIRE(model.body_mask_full_zinit == 0);
		REQUIRE(model.body_mask_full_yinit == 0);
		REQUIRE(model.body_mask_full_xinit == 0);
		REQUIRE(model.bodyMaskBytes() == 0.0);
	}

	SECTION("Full-grid resampled mask with tiny non-zero corner values promotes to float bit-exactly")
	{
		MultidimArray<RFLOAT> orig = makeZeroGrid(D, D, D);
		A3D_ELEM(orig, STARTINGZ(orig), STARTINGY(orig), STARTINGX(orig)) = static_cast<RFLOAT>(1e-6f);
		A3D_ELEM(orig, FINISHINGZ(orig), FINISHINGY(orig), FINISHINGX(orig)) = static_cast<RFLOAT>(2e-6f);
		A3D_ELEM(orig, 0, 0, 0) = static_cast<RFLOAT>(0.75f);

		MlModel model;
		initSingleMaskModel(model, orig);
		const double orig_bytes = model.bodyMaskBytes();

		model.compactBodyMask(model.masks_bodies[0]);
		// Bounding box spans the full grid, so kind 0 storage is still full grid before floatBodyMask().
		REQUIRE_FALSE(model.bodyMaskIsCompact(0));

		const bool promoted = model.floatBodyMask(0);
		if (sizeof(RFLOAT) > sizeof(float))
		{
			REQUIRE(promoted);
			REQUIRE(model.bodyMaskKind(0) == 1);
			REQUIRE(model.bodyMaskIsCompact(0));
			REQUIRE(model.bodyMaskBytes() == Approx(orig_bytes * 0.5));
		}
		else
		{
			REQUIRE_FALSE(promoted);
		}

		MultidimArray<RFLOAT> scratch;
		requireBitExact(model.bodyMaskFull(0, scratch), orig);
	}

	SECTION("All +0.0 mask compacts to single voxel and expands bit-exactly")
	{
		MultidimArray<RFLOAT> orig = makeZeroGrid(D, D, D);
		MlModel model;
		initSingleMaskModel(model, orig);

		model.compactBodyMask(model.masks_bodies[0]);
		REQUIRE(model.bodyMaskIsCompact(0));
		REQUIRE(ZSIZE(model.masks_bodies[0]) == 1);
		REQUIRE(YSIZE(model.masks_bodies[0]) == 1);
		REQUIRE(XSIZE(model.masks_bodies[0]) == 1);

		const bool promoted = model.floatBodyMask(0);
		if (sizeof(RFLOAT) > sizeof(float))
			REQUIRE(promoted);
		else
			REQUIRE_FALSE(promoted);

		MultidimArray<RFLOAT> scratch;
		requireBitExact(model.bodyMaskFull(0, scratch), orig);
	}

	SECTION("Mask containing -0.0 and NaN preserves exact bit patterns")
	{
		MultidimArray<RFLOAT> orig = makeZeroGrid(D, D, D);
		const RFLOAT neg_zero = std::copysign(static_cast<RFLOAT>(0.0), static_cast<RFLOAT>(-1.0));
		const RFLOAT qnan = std::numeric_limits<RFLOAT>::quiet_NaN();
		A3D_ELEM(orig, -4, -3, -2) = neg_zero;
		A3D_ELEM(orig, 2, 3, 4) = qnan;

		MlModel model;
		initSingleMaskModel(model, orig);

		model.compactBodyMask(model.masks_bodies[0]);
		REQUIRE(model.bodyMaskIsCompact(0));
		// Both -0.0 and NaN must stay inside the stored bounding box.
		REQUIRE(STARTINGZ(model.masks_bodies[0]) == -4);
		REQUIRE(FINISHINGZ(model.masks_bodies[0]) == 2);
		REQUIRE(STARTINGY(model.masks_bodies[0]) == -3);
		REQUIRE(FINISHINGY(model.masks_bodies[0]) == 3);
		REQUIRE(STARTINGX(model.masks_bodies[0]) == -2);
		REQUIRE(FINISHINGX(model.masks_bodies[0]) == 4);

		MultidimArray<RFLOAT> scratch;
		requireBitExact(model.bodyMaskFull(0, scratch), orig);

		// Whether or not floatBodyMask promotes (canonical NaN roundtrips in float, non-canonical does not),
		// expansion must remain strictly bit-exact.
		model.floatBodyMask(0);
		requireBitExact(model.bodyMaskFull(0, scratch), orig);
	}

	SECTION("Mask with non-float-exact double stays double and remains bit-exact")
	{
		MultidimArray<RFLOAT> orig = makeZeroGrid(D, D, D);
		// 1.0 / 3.0 is not representable exactly in IEEE-754 binary32 when RFLOAT is double.
		const RFLOAT non_float_val = static_cast<RFLOAT>(1.0) / static_cast<RFLOAT>(3.0);
		A3D_ELEM(orig, -1, 0, 1) = non_float_val;
		A3D_ELEM(orig, 1, 2, 3) = static_cast<RFLOAT>(0.1);

		MlModel model;
		initSingleMaskModel(model, orig);

		model.compactBodyMask(model.masks_bodies[0]);
		REQUIRE(model.bodyMaskIsCompact(0));

		const bool promoted = model.floatBodyMask(0);
		REQUIRE_FALSE(promoted);
		REQUIRE(model.bodyMaskKind(0) == 0);
		REQUIRE(MULTIDIM_SIZE(model.masks_bodies_f[0]) == 0);
		REQUIRE(MULTIDIM_SIZE(model.masks_bodies[0]) > 0);

		MultidimArray<RFLOAT> scratch;
		requireBitExact(model.bodyMaskFull(0, scratch), orig);
	}
}

TEST_CASE("Multibody host mem: 5 overlapping bodies bit-exact vs stock initialiseBodies", "[multibody_host_mem]")
{
	TempDirGuard tmp("/tmp/relion_test_multibody_host_mem_" + std::to_string(static_cast<long>(getpid())));
	const int B = 5;
	const long int D = 24;

	// 5 soft spherical masks with non-zero COMs arranged in a chain so adjacent/nearby pairs overlap
	// strongly while body 4 does not directly overlap body 0 (exercising both kind != 2 and kind == 2
	// branches inside recomputeOverlapMask's oldobody loop, plus transitive overlap for (0, 4)).
	const double centers[B][3] = {
		{-5.0, -3.0, -2.0},
		{-2.0, -1.0, -1.0},
		{ 0.0,  1.0,  0.0},
		{ 2.0,  2.0,  1.0},
		{ 5.0,  3.0,  2.0}
	};

	MetaDataTable MD;
	for (int b = 0; b < B; b++)
	{
		const std::string fn_mrc = tmp.path + "/body_" + std::to_string(b) + ".mrc";
		Image<RFLOAT> img;
		img() = makeSoftSphereMask(D, centers[b][0], centers[b][1], centers[b][2], 2.5, 5.5);
		img.write(FileName(fn_mrc));

		MD.addObject();
		MD.setValue(EMDL_BODY_MASK_NAME, FileName(fn_mrc));
		MD.setValue(EMDL_BODY_ROTATE_RELATIVE_TO, (b == 0) ? 2 : 1);
		MD.setValue(EMDL_BODY_SIGMA_ANG, 10.0);
		MD.setValue(EMDL_BODY_SIGMA_OFFSET_ANGSTROM, 2.0);
	}
	const std::string fn_star = tmp.path + "/bodies.star";
	MD.write(FileName(fn_star));

	SECTION("Standard overlap subtraction (norm_body_mask_overlap = false)")
	{
		MlModel stock;
		stock.pixel_size = 1.0;
		stock.norm_body_mask_overlap = false;
		stock.PPref.resize(B);
		{
			CompactBodyMasksGuard guard(false);
			stock.initialiseBodies(FileName(fn_star), FileName(tmp.path + "/stock"), /*also_initialise_rest=*/false, /*rank=*/1);
		}

		MlModel compact;
		compact.pixel_size = 1.0;
		compact.norm_body_mask_overlap = false;
		compact.PPref.resize(B);
		{
			CompactBodyMasksGuard guard(true);
			compact.initialiseBodies(FileName(fn_star), FileName(tmp.path + "/compact"), /*also_initialise_rest=*/false, /*rank=*/1);
		}

		REQUIRE(stock.nr_bodies == B);
		REQUIRE(compact.nr_bodies == B);
		REQUIRE(compact.masks_bodies.size() == stock.masks_bodies.size());
		// All pairs except (4, 0) overlap (directly or transitively), yielding 5 base + 19 overlap = 24 masks.
		REQUIRE(compact.masks_bodies.size() == static_cast<size_t>(B * B - 1));
		REQUIRE(DIRECT_A2D_ELEM(compact.pointer_body_overlap, 4, 0) == 0);
		REQUIRE(DIRECT_A2D_ELEM(compact.pointer_body_overlap, 4, 3) >= B);
		REQUIRE(DIRECT_A2D_ELEM(compact.pointer_body_overlap, 0, 4) >= B);
		REQUIRE(compact.pointer_body_overlap_inv == stock.pointer_body_overlap_inv);
		for (int ib = 0; ib < B; ib++)
			for (int ob = 0; ob < B; ob++)
				REQUIRE(DIRECT_A2D_ELEM(compact.pointer_body_overlap, ib, ob) ==
				        DIRECT_A2D_ELEM(stock.pointer_body_overlap, ib, ob));

		for (int b = 0; b < B; b++)
		{
			if (sizeof(RFLOAT) > sizeof(float))
				REQUIRE(compact.bodyMaskKind(b) == 1);
		}
		for (size_t e = B; e < compact.masks_bodies.size(); e++)
		{
			REQUIRE(compact.bodyMaskKind(static_cast<int>(e)) == 2);
			REQUIRE(NZYXSIZE(compact.masks_bodies[e]) == 0);
			REQUIRE(MULTIDIM_SIZE(compact.masks_bodies[e]) == 0);
			REQUIRE(MULTIDIM_ARRAY(compact.masks_bodies[e]) == nullptr);
		}
		REQUIRE(compact.bodyMaskBytes() < stock.bodyMaskBytes() * 0.25);

		// Verify every base and overlap mask via bodyMaskFull() and direct recomputeOverlapMask().
		MultidimArray<RFLOAT> scratch;
		for (size_t e = 0; e < stock.masks_bodies.size(); e++)
		{
			const MultidimArray<RFLOAT> &view = compact.bodyMaskFull(static_cast<int>(e), scratch);
			requireBitExact(view, stock.masks_bodies[e]);
		}

		// Also exercise direct recomputeOverlapMask() with both fresh and reused output buffers.
		MultidimArray<RFLOAT> reused_out;
		for (size_t e = B; e < stock.masks_bodies.size(); e++)
		{
			MultidimArray<RFLOAT> fresh_out;
			compact.recomputeOverlapMask(static_cast<int>(e), fresh_out);
			requireBitExact(fresh_out, stock.masks_bodies[e]);

			compact.recomputeOverlapMask(static_cast<int>(e), reused_out);
			requireBitExact(reused_out, stock.masks_bodies[e]);
		}
	}

	SECTION("Normalized overlap masks (norm_body_mask_overlap = true)")
	{
		MlModel stock;
		stock.pixel_size = 1.0;
		stock.norm_body_mask_overlap = true;
		stock.PPref.resize(B);
		{
			CompactBodyMasksGuard guard(false);
			stock.initialiseBodies(FileName(fn_star), FileName(tmp.path + "/stock_norm"), /*also_initialise_rest=*/false, /*rank=*/1);
		}

		MlModel compact;
		compact.pixel_size = 1.0;
		compact.norm_body_mask_overlap = true;
		compact.PPref.resize(B);
		{
			CompactBodyMasksGuard guard(true);
			compact.initialiseBodies(FileName(fn_star), FileName(tmp.path + "/compact_norm"), /*also_initialise_rest=*/false, /*rank=*/1);
		}

		REQUIRE(stock.nr_bodies == B);
		REQUIRE(compact.nr_bodies == B);
		REQUIRE(compact.masks_bodies.size() == static_cast<size_t>(B));
		REQUIRE(stock.masks_bodies.size() == static_cast<size_t>(B));
		REQUIRE(compact.bodyMaskBytes() < stock.bodyMaskBytes());

		MultidimArray<RFLOAT> scratch;
		for (int b = 0; b < B; b++)
		{
			const MultidimArray<RFLOAT> &view = compact.bodyMaskFull(b, scratch);
			requireBitExact(view, stock.masks_bodies[b]);
		}
	}
}

TEST_CASE("Multibody host mem: PPref host buffer release deallocates buffers and resets NZYXSIZE to 0", "[multibody_host_mem]")
{
	// Allocate 3 body projectors (~16.25 MiB each in FP64 => ~48.75 MiB total; ~24.38 MiB in FP32)
	// and assert deterministic structural & pointer deallocation (NZYXSIZE == 0, data == nullptr)
	// rather than relying on loose process-RSS slack.
	constexpr int B = 3;
	constexpr long int Z = 128;
	constexpr long int Y = 128;
	constexpr long int X = 65;

	MlModel model;
	model.nr_bodies = B;
	model.PPref.resize(B);

	for (int b = 0; b < B; ++b)
	{
		model.PPref[b].data.initZeros(Z, Y, X);
		REQUIRE(NZYXSIZE(model.PPref[b].data) == Z * Y * X);
		REQUIRE(MULTIDIM_SIZE(model.PPref[b].data) == Z * Y * X);
		REQUIRE(MULTIDIM_ARRAY(model.PPref[b].data) != nullptr);
		DIRECT_MULTIDIM_ELEM(model.PPref[b].data, 0) = Complex(static_cast<RFLOAT>(b + 1), static_cast<RFLOAT>(-b));
		DIRECT_MULTIDIM_ELEM(model.PPref[b].data, NZYXSIZE(model.PPref[b].data) - 1) = Complex(static_cast<RFLOAT>(2.5), static_cast<RFLOAT>(0.5));
	}

	// Early host projector release (same operation as RELION_MULTIBODY_HOST_MEM after GPU upload)
	for (int b = 0; b < B; ++b)
	{
		model.PPref[b].data.clear();
		REQUIRE(NZYXSIZE(model.PPref[b].data) == 0);
		REQUIRE(MULTIDIM_SIZE(model.PPref[b].data) == 0);
		REQUIRE(MULTIDIM_ARRAY(model.PPref[b].data) == nullptr);
	}

	// Full model teardown clears PPref vector and all body-mask storage cleanly
	model.clear();
	REQUIRE(model.PPref.empty());
	REQUIRE(model.masks_bodies.empty());
	REQUIRE(model.masks_bodies_f.empty());
	REQUIRE(model.bodyMaskBytes() == 0.0);
}

TEST_CASE("Body STAR file: deprecated rlnBodySigmaOffset gives a warning and no offset prior", "[multibody_host_mem]")
{
	TempDirGuard tmp("/tmp/relion_test_body_sigma_offset_" + std::to_string(static_cast<long>(getpid())));
	auto writeBodies = [&](EMDLabel sigma_offset_label, RFLOAT sigma_val = 2.0, int nb = 2) -> FileName
	{
		MetaDataTable MD;
		for (int b = 0; b < nb; b++)
		{
			const std::string fn_mrc = tmp.path + "/body_" + std::to_string(b) + ".mrc";
			Image<RFLOAT> img;
			img() = makeSoftSphereMask(24, (b == 0) ? -4.0 : 4.0, 0.0, 0.0, 2.5, 5.5);
			img.write(FileName(fn_mrc));
			MD.addObject();
			MD.setValue(EMDL_BODY_MASK_NAME, FileName(fn_mrc));
			MD.setValue(EMDL_BODY_ROTATE_RELATIVE_TO, (nb > 1) ? (2 - b) : 1);
			MD.setValue(EMDL_BODY_SIGMA_ANG, 10.0);
			MD.setValue(sigma_offset_label, sigma_val);
		}
		const FileName fn_star(tmp.path + "/bodies.star");
		MD.write(fn_star);
		return fn_star;
	};
	auto load = [&](MlModel &model, const FileName &fn_star, int rank, int nb = 2) -> std::string
	{
		model.pixel_size = 1.5;
		model.norm_body_mask_overlap = false;
		model.PPref.resize(nb);
		std::ostringstream err;
		std::streambuf *old = std::cerr.rdbuf(err.rdbuf());
		try { model.initialiseBodies(fn_star, FileName(tmp.path + "/run"), false, rank); }
		catch (...) { std::cerr.rdbuf(old); throw; }
		std::cerr.rdbuf(old);
		return err.str();
	};

	const FileName fn_old = writeBodies(EMDL_BODY_SIGMA_OFFSET);
	MlModel leader, follower;
	const std::string warning = load(leader, fn_old, 0);
	const size_t pos = warning.find("rlnBodySigmaOffset.");
	REQUIRE(pos != std::string::npos);
	REQUIRE(warning.find("WARNING", pos) == std::string::npos); // once, not per body
	REQUIRE(load(follower, fn_old, 1).find("rlnBodySigmaOffset") == std::string::npos);
	for (int b = 0; b < 2; b++)
	{
		REQUIRE(leader.hasNoOffsetPrior(b));
		REQUIRE(follower.hasNoOffsetPrior(b));
		REQUIRE(leader.sigma_offset_bodies[b] == 0.);
	}
	// Copy constructor, copy assignment, clear(), and initialise() lifecycle
	const MlModel copy = leader;
	REQUIRE(copy.hasNoOffsetPrior(1));
	MlModel assigned;
	assigned = leader;
	REQUIRE(assigned.hasNoOffsetPrior(0));
	REQUIRE(assigned.hasNoOffsetPrior(1));
	assigned.clear();
	REQUIRE_FALSE(assigned.hasNoOffsetPrior(0));
	MlModel reused;
	reused = leader;
	reused.ori_size = 16;
	reused.padding_factor = 2;
	reused.ref_dim = 3;
	reused.data_dim = 2;
	reused.interpolator = TRILINEAR;
	reused.r_min_nn = 10;
	reused.nr_classes = 1;
	reused.nr_bodies = 2;
	reused.nr_groups = 1;
	reused.nr_optics_groups = 1;
	reused.initialise();
	REQUIRE_FALSE(reused.hasNoOffsetPrior(0));
	REQUIRE_FALSE(reused.hasNoOffsetPrior(1));

	// Single-body STAR file (nr_bodies == 1) never triggers multi-body no-offset-prior override
	const FileName fn_single = writeBodies(EMDL_BODY_SIGMA_OFFSET, 2.0, 1);
	MlModel single_body;
	(void)load(single_body, fn_single, 1, 1);
	REQUIRE_FALSE(single_body.hasNoOffsetPrior(0));

	// Explicit rlnBodySigmaOffsetAngst = 2.0 (Gaussian prior, no warning)
	const FileName fn_new = writeBodies(EMDL_BODY_SIGMA_OFFSET_ANGSTROM, 2.0);
	MlModel angst;
	REQUIRE(load(angst, fn_new, 0).find("rlnBodySigmaOffset") == std::string::npos);
	for (int b = 0; b < 2; b++)
	{
		REQUIRE_FALSE(angst.hasNoOffsetPrior(b));
		REQUIRE(angst.sigma_offset_bodies[b] == 2.);
	}

	// Explicit rlnBodySigmaOffsetAngst = 0.0 (zero-sigma prior, no warning, hasNoOffsetPrior == false)
	const FileName fn_zero = writeBodies(EMDL_BODY_SIGMA_OFFSET_ANGSTROM, 0.0);
	MlModel angst_zero;
	REQUIRE(load(angst_zero, fn_zero, 0).find("rlnBodySigmaOffset") == std::string::npos);
	for (int b = 0; b < 2; b++)
	{
		REQUIRE_FALSE(angst_zero.hasNoOffsetPrior(b));
		REQUIRE(angst_zero.sigma_offset_bodies[b] == 0.);
	}
	REQUIRE_FALSE(MlModel().hasNoOffsetPrior(0)); // not multi-body
}
