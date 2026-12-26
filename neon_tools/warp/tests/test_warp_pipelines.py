# Copyright (C) 2026 Ole Unseld / RELION-5 Neon contributors
# SPDX-License-Identifier: GPL-2.0-or-later
"""Wave 2 unit tests: BoxNet2 multi-setting sweep, universal mask-filter, masked CTF, import-polish, PDF reports."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from warp.boxnet2_runner import (
    PickPreset,
    extract_boxnet2_tiles,
    infer_micrograph_boxnet2,
    preprocess_boxnet2_image,
    resample_to_8_angpix,
    stitch_boxnet2_tiles,
)
from warp.boxnet_mask import (
    apply_soft_contaminant_mask,
    combine_masks,
    compute_consensus_picks,
    filter_coords_against_mask,
    parse_pick_presets,
    run_ctf_restore,
    run_mask_filter,
    run_mask_micrographs,
)
from warp.import_polish import run_import_polish
from warp.reporting import write_motion_ctf_pdf, write_picking_sweep_pdf
from warp.star_io import (
    StarBlock,
    make_default_optics_block,
    read_star_blocks,
    write_star_blocks,
)
from warp.xml_bridge import write_minimal_warp_movie_xml


class TestWarpPipelines(unittest.TestCase):
    def test_boxnet2_tile_stitch_roundtrip_and_single_pass_sweep(self) -> None:
        # Synthetic 1024x1024 micrograph at 2.0 A/px -> 256x256 at 8.0 A/px
        rng = np.random.default_rng(42)
        mic = rng.normal(10.0, 2.0, size=(1024, 1024)).astype(np.float32)
        img8, sx, sy = resample_to_8_angpix(mic, src_angpix=2.0, target_angpix=8.0)
        self.assertEqual(img8.shape, (256, 256))
        self.assertAlmostEqual(sx, 0.25)
        self.assertAlmostEqual(sy, 0.25)

        norm8 = preprocess_boxnet2_image(img8)
        self.assertEqual(norm8.shape, (256, 256))
        tiles, meta = extract_boxnet2_tiles(norm8)
        stitched = stitch_boxnet2_tiles(tiles, meta)
        self.assertEqual(stitched.shape, (1, 256, 256))
        np.testing.assert_allclose(stitched[0], norm8, atol=1e-5)

        # Synthetic 3-class BoxNet2 mock network with 2 particles (one near contaminant, one in clean ice)
        def mock_net(tiles_in: np.ndarray) -> np.ndarray:
            n, th, tw = tiles_in.shape
            out = np.zeros((n, 3, th, tw), dtype=np.float32)
            out[:, 0, :, :] = 1.0  # background (sums to 1.0)
            # Place contaminant blob (class 2) in top-left corner of valid interior (64+10..64+70)
            out[:, 2, 74:134, 74:134] = 0.98
            out[:, 0, 74:134, 74:134] = 0.02
            # Particle A: high score (0.95) in clean ice at (y=200, x=200) -> tile coord (264, 264)
            out[:, 1, 260:268, 260:268] = 0.95
            out[:, 0, 260:268, 260:268] = 0.05
            # Particle B: medium score (0.65) in clean ice at (y=180, x=150) -> tile coord (244, 214)
            out[:, 1, 240:248, 210:218] = 0.65
            out[:, 0, 240:248, 210:218] = 0.35
            # Particle C: high score (0.92) right next to contaminant edge (70, 70) -> (72, 72) dist=22.6 A < 40 A radius
            out[:, 1, 134:138, 134:138] = 0.92
            out[:, 0, 134:138, 134:138] = 0.08
            return out

        presets = [
            PickPreset("bn2_t0.5_d80_m0", "boxnet2", 0.5, 80.0, 0.0),
            PickPreset("bn2_t0.8_d80_m0", "boxnet2", 0.8, 80.0, 0.0),
            PickPreset("bn2_t0.5_d80_m200", "boxnet2", 0.5, 80.0, 200.0),
        ]
        with tempfile.TemporaryDirectory() as td:
            mtif = Path(td) / "mic01.tif"
            picks_map, mask8, mpct = infer_micrograph_boxnet2(
                mic, src_angpix=2.0, session_or_fn=mock_net, presets=presets, mask_out_tif=mtif
            )
            self.assertTrue(mtif.is_file())
            self.assertGreater(mpct, 3.0)
            # At t=0.5, m=0: Particle A and B survive; Particle C is culled by contaminant radius
            self.assertEqual(len(picks_map["bn2_t0.5_d80_m0"]), 2)
            # At t=0.8, m=0: only Particle A (0.95) survives
            self.assertEqual(len(picks_map["bn2_t0.8_d80_m0"]), 1)
            # At t=0.5, m=200 A: stricter distance keeps only Particle A far from contaminant
            self.assertGreaterEqual(len(picks_map["bn2_t0.5_d80_m0"]), len(picks_map["bn2_t0.5_d80_m200"]))

    def test_parse_presets_and_consensus_picks(self) -> None:
        presets = parse_pick_presets(
            engine="both", threshold=0.5, diameter=150.0, mask_distance=20.0, presets_spec="t=0.3,0.7;d=150;m=0,20"
        )
        # 2 engines x 5 unique tuples (primary + 4 Cartesian)
        self.assertEqual(len(presets), 10)
        self.assertEqual(presets[0].engine, "boxnet3")

        c3 = {"mic01": [(100.0, 100.0, 0.9), (300.0, 300.0, 0.8)]}
        c2 = {"mic01": [(102.0, 99.0, 0.85), (500.0, 500.0, 0.7)]}
        cons, jaccard = compute_consensus_picks(c3, c2, match_radius_px=10.0)
        self.assertEqual(len(cons["mic01"]), 1)
        self.assertAlmostEqual(jaccard, 1.0 / 3.0, places=4)

    def test_universal_mask_filter_coords_and_particles_and_union(self) -> None:
        mask_a = np.zeros((100, 100), dtype=np.float32)
        mask_a[0:30, 0:30] = 1.0
        mask_b = np.zeros((100, 100), dtype=np.float32)
        mask_b[70:100, 70:100] = 1.0
        comb = combine_masks(mask_a, mask_b, mode="union")
        assert comb is not None
        self.assertAlmostEqual(float(comb.mean()), 0.18, places=3)

        keep = filter_coords_against_mask(
            [(100.0, 100.0), (400.0, 400.0), (750.0, 750.0)],
            comb,
            mic_width=800,
            mic_height=800,
            mic_angpix=1.0,
            diameter_angst=100.0,
            min_mask_distance_angst=20.0,
        )
        self.assertEqual(keep, [False, True, False])

        # Test end-to-end run_mask_filter on autopick.star and particles.star
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            import tifffile  # type: ignore

            mdir = root / "masks"
            mdir.mkdir()
            tifffile.imwrite(str(mdir / "mic01.tif"), mask_a)

            # Autopick STAR
            cfile = root / "mic01_topaz.star"
            write_star_blocks(
                cfile,
                [
                    StarBlock(
                        name="coordinates",
                        columns=["_rlnCoordinateX", "_rlnCoordinateY", "_rlnAutopickFigureOfMerit"],
                        rows=[
                            {"_rlnCoordinateX": "50.0", "_rlnCoordinateY": "50.0", "_rlnAutopickFigureOfMerit": "2.0"},
                            {"_rlnCoordinateX": "500.0", "_rlnCoordinateY": "500.0", "_rlnAutopickFigureOfMerit": "3.0"},
                        ],
                    )
                ],
            )
            ap_in = root / "autopick.star"
            write_star_blocks(
                ap_in,
                [
                    StarBlock(
                        name="coordinate_files",
                        columns=["_rlnMicrographName", "_rlnMicrographCoordinates"],
                        rows=[{"_rlnMicrographName": "Movies/mic01.mrc", "_rlnMicrographCoordinates": str(cfile)}],
                    )
                ],
            )
            out_ap_dir = root / "out_ap"
            rc = run_mask_filter(
                argparse.Namespace(
                    in_star=str(ap_in),
                    out_dir=str(out_ap_dir),
                    masks_star=None,
                    mask_dir=str(mdir),
                    mask_dir_secondary=None,
                    combine="union",
                    in_mics=None,
                    generate_if_missing=False,
                    boxnet3_model=None,
                    boxnet2_model=None,
                    diameter=100.0,
                    mask_distance=20.0,
                    max_mask_pct=100.0,
                    max_ctf_res=999.0,
                    in_place=False,
                    workers=2,
                    warp_bin=None,
                    gpu="",
                    perdevice=None,
                    scratch_dir=None,
                    pipeline_control=None,
                    neon_dry_run=False,
                    telemetry_json=None,
                )
            )
            self.assertEqual(rc, 0)
            out_cf = read_star_blocks(out_ap_dir / "autopick.star")["coordinate_files"].rows[0]
            kept_c = read_star_blocks(out_cf["_rlnMicrographCoordinates"])["coordinates"].rows
            self.assertEqual(len(kept_c), 1)
            self.assertAlmostEqual(float(kept_c[0]["_rlnCoordinateX"]), 500.0)

            # Particles STAR preserving _rlnRandomSubset and data_optics
            p_in = root / "particles.star"
            write_star_blocks(
                p_in,
                [
                    make_default_optics_block(pixel_size=1.0, original_pixel_size=1.0, image_size=128, is_particles=True),
                    StarBlock(
                        name="particles",
                        columns=["_rlnCoordinateX", "_rlnCoordinateY", "_rlnMicrographName", "_rlnOpticsGroup", "_rlnRandomSubset"],
                        rows=[
                            {"_rlnCoordinateX": "50.0", "_rlnCoordinateY": "50.0", "_rlnMicrographName": "Movies/mic01.mrc", "_rlnOpticsGroup": "1", "_rlnRandomSubset": "1"},
                            {"_rlnCoordinateX": "550.0", "_rlnCoordinateY": "550.0", "_rlnMicrographName": "Movies/mic01.mrc", "_rlnOpticsGroup": "1", "_rlnRandomSubset": "2"},
                        ],
                    ),
                ],
            )
            out_p_dir = root / "out_parts"
            rc2 = run_mask_filter(
                argparse.Namespace(
                    in_star=str(p_in),
                    out_dir=str(out_p_dir),
                    masks_star=None,
                    mask_dir=str(mdir),
                    mask_dir_secondary=None,
                    combine="union",
                    in_mics=None,
                    generate_if_missing=False,
                    boxnet3_model=None,
                    boxnet2_model=None,
                    diameter=100.0,
                    mask_distance=20.0,
                    max_mask_pct=100.0,
                    max_ctf_res=999.0,
                    in_place=False,
                    workers=2,
                    warp_bin=None,
                    gpu="",
                    perdevice=None,
                    scratch_dir=None,
                    pipeline_control=None,
                    neon_dry_run=False,
                    telemetry_json=None,
                )
            )
            self.assertEqual(rc2, 0)
            p_out_blks = read_star_blocks(out_p_dir / "particles.star")
            self.assertIn("optics", p_out_blks)
            self.assertEqual(len(p_out_blks["particles"].rows), 1)
            self.assertEqual(p_out_blks["particles"].rows[0]["_rlnRandomSubset"], "2")

    def test_soft_contaminant_masking_and_ctf_restore(self) -> None:
        # Inject bright gold-like contaminant patch into left quarter of synthetic micrograph
        rng = np.random.default_rng(7)
        clean = rng.normal(100.0, 5.0, size=(512, 512)).astype(np.float32)
        contaminated = clean.copy()
        contaminated[:, :128] += 500.0  # massive gold foil contrast

        mask_8a = np.zeros((64, 64), dtype=np.float32)
        mask_8a[:, :16] = 1.0

        masked, mpct, applied = apply_soft_contaminant_mask(
            contaminated, mask_8a, mic_angpix=1.0, feather_angst=32.0, fill_mode="mean"
        )
        self.assertTrue(applied)
        self.assertAlmostEqual(mpct, 25.0, places=1)
        # Gold spike is gone (replaced with clean-ice median ~100)
        self.assertLess(abs(float(masked[:, :100].mean()) - 100.0), 2.0)
        # Clean ice far from mask is untouched!
        np.testing.assert_allclose(masked[:, 256:], clean[:, 256:], atol=1e-4)

        # End-to-end mask-micrographs + ctf-restore preserves untouched original path!
        with tempfile.TemporaryDirectory() as td:
            import mrcfile  # type: ignore
            import tifffile  # type: ignore

            root = Path(td)
            mic_p = root / "Movies" / "mic01.mrc"
            mic_p.parent.mkdir()
            with mrcfile.new(str(mic_p), overwrite=True) as fh:
                fh.set_data(contaminated)
                fh.voxel_size = (1.0, 1.0, 1.0)
            mdir = root / "masks"
            mdir.mkdir()
            tifffile.imwrite(str(mdir / "mic01.tif"), mask_8a)

            in_mics = root / "corrected_micrographs.star"
            write_star_blocks(
                in_mics,
                [
                    make_default_optics_block(pixel_size=1.0, original_pixel_size=1.0),
                    StarBlock(
                        name="micrographs",
                        columns=["_rlnMicrographName", "_rlnOpticsGroup"],
                        rows=[{"_rlnMicrographName": str(mic_p), "_rlnOpticsGroup": "1"}],
                    ),
                ],
            )
            mm_out = root / "masked_job"
            rc = run_mask_micrographs(
                argparse.Namespace(
                    in_mics=str(in_mics),
                    out_dir=str(mm_out),
                    masks_star=None,
                    mask_dir=str(mdir),
                    generate_if_missing=False,
                    mask_engine="boxnet3",
                    boxnet3_model=None,
                    boxnet2_model=None,
                    feather_angst=32.0,
                    fill_mode="mean",
                    max_mask_pct=95.0,
                    workers=2,
                    warp_bin=None,
                    gpu="",
                    perdevice=None,
                    scratch_dir=None,
                    pipeline_control=None,
                    neon_dry_run=False,
                    telemetry_json=None,
                )
            )
            self.assertEqual(rc, 0)
            masked_star = mm_out / "masked_micrographs.star"
            self.assertTrue(masked_star.is_file())

            # Simulate CTFFIND writing .ctf + _ctffind4.log into masked_mics/ and micrographs_ctf.star
            fake_ctf = root / "micrographs_ctf.star"
            m_blks = read_star_blocks(masked_star)
            m_blks["micrographs"].ensure_column("_rlnDefocusU", "15000.0")
            write_star_blocks(fake_ctf, [m_blks["optics"], m_blks["micrographs"]])
            fake_ps = mm_out / "masked_mics" / "mic01.ctf"
            fake_log = mm_out / "masked_mics" / "mic01_ctffind4.log"
            fake_ps.write_bytes(b"CTF")
            fake_log.write_text("LOG\n", encoding="utf-8")

            rc_r = run_ctf_restore(
                argparse.Namespace(
                    ctf_star=str(fake_ctf),
                    mask_map=str(mm_out / "mask_map.json"),
                    out_star=None,
                    cleanup_masked=True,
                    pipeline_control=None,
                )
            )
            self.assertEqual(rc_r, 0)
            restored = read_star_blocks(fake_ctf)["micrographs"].rows[0]
            self.assertEqual(restored["_rlnMicrographName"], str(mic_p))
            # Temporary masked .mrc removed while CTFFIND .ctf & .log outputs survive intact!
            self.assertFalse((mm_out / "masked_mics" / "mic01.mrc").exists())
            self.assertTrue(fake_ps.is_file())
            self.assertTrue(fake_log.is_file())

    def test_import_polish_upgrades_legacy_warp_particles(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            import mrcfile  # type: ignore

            root = Path(td)
            warp_dir = root / "ext_warp"
            (warp_dir / "average").mkdir(parents=True)
            movies_dir = root / "raw_movies"
            movies_dir.mkdir()

            # Synthetic 4-frame movie + aligned average + Warp XML
            with mrcfile.new(str(movies_dir / "mic01.mrc"), overwrite=True) as fh:
                fh.set_data(np.zeros((4, 64, 64), dtype=np.float32))
            with mrcfile.new(str(warp_dir / "average" / "mic01.mrc"), overwrite=True) as fh:
                fh.set_data(np.zeros((64, 64), dtype=np.float32))
            write_minimal_warp_movie_xml(warp_dir / "mic01.xml", pixel_size=0.885, voltage_kv=200.0, cs_mm=1.4, defocus_um=1.5)

            # Legacy Windows Warp 1.0.9 particles.star (no data_optics, rlnOriginX/Y in px)
            legacy_p = warp_dir / "particles.star"
            write_star_blocks(
                legacy_p,
                [
                    StarBlock(
                        name="",
                        columns=[
                            "_rlnCoordinateX",
                            "_rlnCoordinateY",
                            "_rlnMicrographName",
                            "_rlnImageName",
                            "_rlnOriginX",
                            "_rlnOriginY",
                            "_rlnDetectorPixelSize",
                            "_rlnMagnification",
                            "_rlnVoltage",
                            "_rlnSphericalAberration",
                            "_rlnAmplitudeContrast",
                        ],
                        rows=[
                            {
                                "_rlnCoordinateX": "32.0",
                                "_rlnCoordinateY": "32.0",
                                "_rlnMicrographName": "mic01.mrc",
                                "_rlnImageName": "000001@particles/mic01.mrcs",
                                "_rlnOriginX": "2.0",
                                "_rlnOriginY": "-1.0",
                                "_rlnDetectorPixelSize": "5.0",
                                "_rlnMagnification": "56497.175",
                                "_rlnVoltage": "200.0",
                                "_rlnSphericalAberration": "1.4",
                                "_rlnAmplitudeContrast": "0.1",
                            }
                        ],
                    )
                ],
            )

            out_dir = root / "PolishImport"
            rc = run_import_polish(
                argparse.Namespace(
                    warp_dir=str(warp_dir),
                    movies_dir=str(movies_dir),
                    out_dir=str(out_dir),
                    in_particles=str(legacy_p),
                    gainref="",
                    defect_file="",
                    angpix=0.885,
                    bin_factor=1.0,
                    dose_per_frame=1.277,
                    pre_exposure=0.0,
                    voltage=200.0,
                    cs=1.4,
                    amplitude_contrast=0.1,
                    n_frames=4,
                    pipeline_control=None,
                    neon_dry_run=False,
                )
            )
            self.assertEqual(rc, 0)
            corr_blks = read_star_blocks(out_dir / "corrected_micrographs.star")
            p_blks = read_star_blocks(out_dir / "particles.star")
            self.assertIn("optics", p_blks)
            self.assertEqual(p_blks["optics"].rows[0]["_rlnCtfDataAreCtfPremultiplied"], "0")
            p0 = p_blks["particles"].rows[0]
            self.assertEqual(p0["_rlnMicrographName"], corr_blks["micrographs"].rows[0]["_rlnMicrographName"])
            self.assertIn("_rlnOriginXAngst", p0)
            self.assertNotIn("_rlnDetectorPixelSize", p0)
            self.assertAlmostEqual(float(p0["_rlnOriginXAngst"]), 2.0 * 0.885, places=2)

    def test_headless_okabe_ito_pdfs_and_cli_dry_runs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p1 = write_motion_ctf_pdf(
                Path(td) / "mc.pdf",
                title="Test Motion CTF",
                total_motion=[10.0, 12.5, 9.8],
                early_motion=[3.1, 4.0, 2.9],
                defocus_um=[1.2, 1.5, 1.8],
                astig_angst=[120.0, 250.0, 180.0],
                ctf_res_angst=[3.4, 3.8, 4.1],
                mask_pct=[5.0, 12.0, 8.5],
            )
            self.assertGreater(p1.stat().st_size, 1000)

            p2 = write_picking_sweep_pdf(
                Path(td) / "pick.pdf",
                title="Test Pick Sweep",
                primary_counts=[120, 150, 95],
                mask_pcts=[5.0, 12.0, 8.5],
                preset_summary=[
                    {"preset_id": "boxnet3_t0.50_d150_m20", "total_picks": 365},
                    {"preset_id": "boxnet2_t0.50_d150_m20", "total_picks": 410},
                ],
            )
            self.assertGreater(p2.stat().st_size, 1000)

        env = os.environ.copy()
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2])
        with tempfile.TemporaryDirectory() as td_cli:
            out_x = str(Path(td_cli) / "x")
            warp_w = str(Path(td_cli) / "w")
            movies_m = str(Path(td_cli) / "m")
            for sub_argv in (
                ["probe", "--json", "--allow-missing"],
                ["preprocess", "--i", "a.star", "--o", out_x, "--neon-dry-run"],
                ["motion-ctf", "--i", "a.star", "--o", out_x, "--neon-dry-run"],
                ["ctf", "--i", "a.star", "--o", out_x, "--reuse-from-warp", "--neon-dry-run"],
                ["boxnet", "--i", "a.star", "--o", out_x, "--engine", "both", "--presets", "t=0.5,0.7;d=150;m=20", "--neon-dry-run"],
                ["mask-filter", "--i", "a.star", "--o", out_x, "--neon-dry-run"],
                ["mask-micrographs", "--i", "a.star", "--o", out_x, "--neon-dry-run"],
                ["extract", "--i", "a.star", "--coords", "b.star", "--o", out_x, "--box-size", "256", "--source", "movie", "--neon-dry-run"],
                ["import-polish", "--warp-dir", warp_w, "--movies-dir", movies_m, "--o", out_x, "--angpix", "0.885", "--dose-per-frame", "1.2", "--neon-dry-run"],
            ):
                proc = subprocess.run([sys.executable, "-m", "warp", *sub_argv], capture_output=True, text=True, env=env, check=False)
                self.assertEqual(proc.returncode, 0, f"Failed {sub_argv}: {proc.stderr}")
                parsed = json.loads(proc.stdout)
                self.assertIsInstance(parsed, dict)

    def test_nvme_staging_batch_planner_multi_tb_and_concurrent_shrink(self) -> None:
        from collections import namedtuple
        from warp.perf_io import (
            has_explicit_local_scratch,
            parse_stage_movie_limits,
            select_next_staging_batch,
        )

        DiskUsage = namedtuple("DiskUsage", ["total", "used", "free"])
        GiB = 1024**3

        # 500 movies x 10 GiB = 5 TB dataset on a 500 GiB NVMe (cap 64 GiB, reserve 50 GiB)
        movies = [f"mov_{i:04d}.tif" for i in range(500)]
        offset = 0
        batches = []
        while offset < len(movies):
            b, raw_b, budget_b, _ = select_next_staging_batch(
                movies[offset:],
                lambda _: 10 * GiB,
                Path("/tmp"),
                max_count=0,
                max_stage_gb=64.0,
                min_free_gb=50.0,
                disk_usage_fn=lambda _: DiskUsage(500 * GiB, 200 * GiB, 300 * GiB),
            )
            self.assertGreater(len(b), 0)
            # 6 x 10 GiB x 1.05 = 63 GiB <= 64 GiB; 7 would exceed 64 GiB
            self.assertLessEqual(len(b), 6)
            self.assertLessEqual(raw_b, budget_b)
            batches.append(b)
            offset += len(b)
        self.assertEqual(sum(len(b) for b in batches), 500)
        self.assertEqual([m for b in batches for m in b], movies)

        # Low headroom (48 GiB free < 50 GiB reserve) -> empty batch signals zero-copy NAS fallback
        b_low, raw_low, budget_low, _ = select_next_staging_batch(
            movies,
            lambda _: 2 * GiB,
            Path("/tmp"),
            max_stage_gb=64.0,
            min_free_gb=50.0,
            disk_usage_fn=lambda _: DiskUsage(500 * GiB, 452 * GiB, 48 * GiB),
        )
        self.assertEqual(b_low, [])
        self.assertEqual(raw_low, 0)
        self.assertEqual(budget_low, 0)

        # Dynamic live shrink simulation across batches (concurrent SLURM job takes NVMe space)
        free_seq = iter([200 * GiB, 75 * GiB, 45 * GiB])
        b1, _, _, _ = select_next_staging_batch(
            movies[:20],
            lambda _: 10 * GiB,
            Path("/tmp"),
            max_stage_gb=64.0,
            min_free_gb=50.0,
            disk_usage_fn=lambda _: DiskUsage(500 * GiB, 0, next(free_seq)),
        )
        b2, _, _, _ = select_next_staging_batch(
            movies[len(b1) : 20],
            lambda _: 10 * GiB,
            Path("/tmp"),
            max_stage_gb=64.0,
            min_free_gb=50.0,
            disk_usage_fn=lambda _: DiskUsage(500 * GiB, 0, next(free_seq)),
        )
        b3, _, _, _ = select_next_staging_batch(
            movies[len(b1) + len(b2) : 20],
            lambda _: 10 * GiB,
            Path("/tmp"),
            max_stage_gb=64.0,
            min_free_gb=50.0,
            disk_usage_fn=lambda _: DiskUsage(500 * GiB, 0, next(free_seq)),
        )
        self.assertEqual(len(b1), 6)  # bounded by 64 GiB cap
        self.assertEqual(len(b2), 2)  # 75 - 50 = 25 GiB usable -> 2 x 10.5 GiB fits
        self.assertEqual(len(b3), 0)  # 45 < 50 reserve -> NAS fallback

        # Explicit max_count caps batch size even when byte budget allows more
        b_cap, _, _, _ = select_next_staging_batch(
            movies[:20],
            lambda _: 1 * GiB,
            Path("/tmp"),
            max_count=3,
            max_stage_gb=64.0,
            min_free_gb=50.0,
            disk_usage_fn=lambda _: DiskUsage(500 * GiB, 100 * GiB, 400 * GiB),
        )
        self.assertEqual(len(b_cap), 3)

        # has_explicit_local_scratch never auto-stages on implicit /tmp or unwritable paths
        old_env = os.environ.pop("RELION_WARP_SCRATCH_DIR", None)
        try:
            self.assertFalse(has_explicit_local_scratch(None))
            self.assertFalse(has_explicit_local_scratch(""))
            self.assertFalse(has_explicit_local_scratch("/proc/nonexistent_nvme_mount_xyz"))
            with tempfile.TemporaryDirectory() as td_ok:
                self.assertTrue(has_explicit_local_scratch(td_ok))
                os.environ["RELION_WARP_SCRATCH_DIR"] = td_ok
                self.assertTrue(has_explicit_local_scratch(None))
                os.environ["RELION_WARP_SCRATCH_DIR"] = "/proc/nonexistent_nvme_mount_xyz"
                self.assertFalse(has_explicit_local_scratch(None))
        finally:
            if old_env is None:
                os.environ.pop("RELION_WARP_SCRATCH_DIR", None)
            else:
                os.environ["RELION_WARP_SCRATCH_DIR"] = old_env

        # parse_stage_movie_limits respects --no-stage-movies, env vars, and rejects 0/neg/NaN/Inf caps
        en, mx, mn, cnt = parse_stage_movie_limits(
            argparse.Namespace(no_stage_movies=True, scratch_max_gb=32.0, scratch_min_free_gb=25.0, batch_size=8)
        )
        self.assertEqual((en, mx, mn, cnt), (False, 32.0, 25.0, 8))

        _, mx_nan, mn_inf, _ = parse_stage_movie_limits(
            argparse.Namespace(no_stage_movies=False, scratch_max_gb=float("nan"), scratch_min_free_gb=float("inf"), batch_size=0)
        )
        self.assertEqual((mx_nan, mn_inf), (64.0, 50.0))

        # max_stage_gb <= 0 must cap budget to 0 (safe NAS fallback), NEVER unlimited!
        b_zero, _, budget_zero, _ = select_next_staging_batch(
            movies[:5],
            lambda _: 1 * GiB,
            Path("/tmp"),
            max_stage_gb=0.0,
            min_free_gb=50.0,
            disk_usage_fn=lambda _: DiskUsage(500 * GiB, 100 * GiB, 400 * GiB),
        )
        self.assertEqual(b_zero, [])
        self.assertEqual(budget_zero, 0)

        b_neg, _, budget_neg, _ = select_next_staging_batch(
            movies[:5],
            lambda _: 1 * GiB,
            Path("/tmp"),
            max_stage_gb=-10.0,
            min_free_gb=50.0,
            disk_usage_fn=lambda _: DiskUsage(500 * GiB, 100 * GiB, 400 * GiB),
        )
        self.assertEqual(b_neg, [])
        self.assertEqual(budget_neg, 0)

    def test_stage_or_link_batch_enospc_mid_batch_recovery(self) -> None:
        import errno
        from unittest import mock
        from warp import preprocess as pp_mod

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            nas = root / "nas"
            nas.mkdir()
            rows = []
            for i in range(3):
                m = nas / f"mov_{i}.tif"
                m.write_bytes(b"movie-data-" * 100)
                rows.append({"_rlnMicrographMovieName": str(m)})

            b_links = root / "b_links"
            b_cache = root / "b_cache"
            calls = {"n": 0}
            real_copy = pp_mod.atomic_copy_file

            def flaky_copy(src: Path, dst: Path) -> None:
                calls["n"] += 1
                if calls["n"] == 2:
                    raise OSError(errno.ENOSPC, "No space left on device")
                real_copy(src, dst)

            with mock.patch.object(pp_mod, "atomic_copy_file", side_effect=flaky_copy):
                staged_ok, staged_bytes = pp_mod._stage_or_link_batch(
                    rows, b_links, b_cache, stage_to_nvme=True, batch_label="batch-001"
                )

            self.assertFalse(staged_ok)
            self.assertEqual(staged_bytes, 0)
            self.assertFalse(b_cache.exists())
            for i in range(3):
                lnk = b_links / f"mov_{i}.tif"
                self.assertTrue(lnk.is_symlink())
                self.assertEqual(lnk.resolve(), (nas / f"mov_{i}.tif").resolve())

    def test_multi_optics_validation_uniform_heterogeneous_and_unreferenced(self) -> None:
        from unittest import mock
        from warp import motion_ctf as mc_mod
        from warp import preprocess as pp_mod
        from warp import extract as ex_mod
        from warp.env_probe import GpuDeviceInfo, WarpCapabilities
        from warp.star_io import resolve_uniform_warp_optics

        def _make_optics(rows: list[dict[str, str]]) -> StarBlock:
            cols = [
                "_rlnOpticsGroupName",
                "_rlnOpticsGroup",
                "_rlnMicrographOriginalPixelSize",
                "_rlnMicrographPixelSize",
                "_rlnVoltage",
                "_rlnSphericalAberration",
                "_rlnAmplitudeContrast",
            ]
            return StarBlock(name="optics", columns=cols, rows=rows)

        # 1) Homogeneous EPU AFIS multi-optics (same angpix/voltage/Cs/Q0) -> ALLOWED
        afis_opt = _make_optics([
            {"_rlnOpticsGroupName": "AFIS_1", "_rlnOpticsGroup": "1", "_rlnMicrographOriginalPixelSize": "0.885", "_rlnMicrographPixelSize": "0.885", "_rlnVoltage": "300.0", "_rlnSphericalAberration": "2.7", "_rlnAmplitudeContrast": "0.1"},
            {"_rlnOpticsGroupName": "AFIS_2", "_rlnOpticsGroup": "2", "_rlnMicrographOriginalPixelSize": "0.885", "_rlnMicrographPixelSize": "0.885", "_rlnVoltage": "300.0", "_rlnSphericalAberration": "2.7", "_rlnAmplitudeContrast": "0.1"},
        ])
        rows_both = [{"_rlnOpticsGroup": "1"}, {"_rlnOpticsGroup": "2"}]
        res = resolve_uniform_warp_optics(afis_opt, rows_both)
        self.assertEqual(float(res["_rlnMicrographOriginalPixelSize"]), 0.885)

        # 2) Unreferenced heterogeneous group (group 1 is 2.0 A/px but only group 2 at 0.885 is referenced) -> ALLOWED, returns group 2
        mixed_opt = _make_optics([
            {"_rlnOpticsGroupName": "og1", "_rlnOpticsGroup": "1", "_rlnMicrographOriginalPixelSize": "2.000", "_rlnMicrographPixelSize": "2.000", "_rlnVoltage": "200.0", "_rlnSphericalAberration": "1.4", "_rlnAmplitudeContrast": "0.1"},
            {"_rlnOpticsGroupName": "og2", "_rlnOpticsGroup": "2", "_rlnMicrographOriginalPixelSize": "0.885", "_rlnMicrographPixelSize": "0.885", "_rlnVoltage": "300.0", "_rlnSphericalAberration": "2.7", "_rlnAmplitudeContrast": "0.1"},
        ])
        res_subset = resolve_uniform_warp_optics(mixed_opt, [{"_rlnOpticsGroup": "2"}])
        self.assertEqual(res_subset["_rlnOpticsGroup"], "2")
        self.assertAlmostEqual(float(res_subset["_rlnMicrographOriginalPixelSize"]), 0.885)

        # 3) Heterogeneous referenced optics groups -> REFUSED with clear ValueError
        with self.assertRaisesRegex(ValueError, "uniform"):
            resolve_uniform_warp_optics(mixed_opt, rows_both)

        # 4) Missing referenced optics group ID -> REFUSED
        with self.assertRaisesRegex(ValueError, "absent"):
            resolve_uniform_warp_optics(mixed_opt, [{"_rlnOpticsGroup": "99"}])

        # 5) End-to-end entry-point refusal for motion-ctf, preprocess, and extract on mixed-optics STAR
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            movies_star = root / "movies_2og.star"
            mics_star = root / "mics_2og.star"
            write_star_blocks(
                movies_star,
                [
                    mixed_opt,
                    StarBlock(
                        name="movies",
                        columns=["_rlnMicrographMovieName", "_rlnOpticsGroup"],
                        rows=[
                            {"_rlnMicrographMovieName": "Movies/a.tif", "_rlnOpticsGroup": "1"},
                            {"_rlnMicrographMovieName": "Movies/b.tif", "_rlnOpticsGroup": "2"},
                        ],
                    ),
                ],
            )
            write_star_blocks(
                mics_star,
                [
                    mixed_opt,
                    StarBlock(
                        name="micrographs",
                        columns=["_rlnMicrographName", "_rlnOpticsGroup"],
                        rows=[
                            {"_rlnMicrographName": "Movies/a.mrc", "_rlnOpticsGroup": "1"},
                            {"_rlnMicrographName": "Movies/b.mrc", "_rlnOpticsGroup": "2"},
                        ],
                    ),
                ],
            )
            from warp.__main__ import build_parser

            parser = build_parser()
            fake_caps = WarpCapabilities(
                warp_tools="/fake/WarpTools",
                native_accel_ok=True,
                gpus=[GpuDeviceInfo(0, 0, "FakeGPU", 24000, 20000)],
            )
            with mock.patch.object(mc_mod, "probe_warp_environment", return_value=fake_caps), \
                 mock.patch.object(mc_mod, "ensure_warp_runtime_ready", return_value=None):
                mc_args = parser.parse_args(["motion-ctf", "--i", str(movies_star), "--o", str(root / "mc_out")])
                with self.assertRaisesRegex(ValueError, "uniform"):
                    mc_mod.run_motion_ctf(mc_args)
            with mock.patch.object(pp_mod, "probe_warp_environment", return_value=fake_caps), \
                 mock.patch.object(pp_mod, "ensure_warp_runtime_ready", return_value=None):
                pp_args = parser.parse_args(["preprocess", "--i", str(movies_star), "--o", str(root / "pp_out")])
                with self.assertRaisesRegex(ValueError, "uniform"):
                    pp_mod.run_preprocess(pp_args)
            ex_args = parser.parse_args(["extract", "--i", str(mics_star), "--o", str(root / "ex_out"), "--box-size", "64"])
            with self.assertRaisesRegex(ValueError, "uniform"):
                ex_mod.run_extract(ex_args)

    def test_p6_11_xml_local_movement_included_in_polishing_shifts(self) -> None:
        """P6-11: GridLocalMovementX/Y must be included at (0.5, 0.5, w) in polishing shifts & motion stats."""
        from warp.xml_bridge import read_warp_movie_xml

        with tempfile.TemporaryDirectory() as td:
            xml_p = Path(td) / "mov01.xml"
            xml_p.write_text(
                """<?xml version="1.0" encoding="utf-8"?>
<Movie>
  <CTF>
    <Param Name="PixelSize" Value="1.0" />
    <Param Name="Cs" Value="2.7" />
    <Param Name="Voltage" Value="300" />
    <Param Name="Amplitude" Value="0.07" />
    <Param Name="Defocus" Value="1.5" />
  </CTF>
  <GridMovementX Width="1" Height="1" Depth="2">
    <Node X="0" Y="0" Z="0" Value="0.0" />
    <Node X="0" Y="0" Z="1" Value="2.0" />
  </GridMovementX>
  <GridMovementY Width="1" Height="1" Depth="2">
    <Node X="0" Y="0" Z="0" Value="0.0" />
    <Node X="0" Y="0" Z="1" Value="-1.0" />
  </GridMovementY>
  <GridLocalMovementX Width="1" Height="1" Depth="2">
    <Node X="0" Y="0" Z="0" Value="0.0" />
    <Node X="0" Y="0" Z="1" Value="1.5" />
  </GridLocalMovementX>
  <GridLocalMovementY Width="1" Height="1" Depth="2">
    <Node X="0" Y="0" Z="0" Value="0.0" />
    <Node X="0" Y="0" Z="1" Value="0.5" />
  </GridLocalMovementY>
</Movie>
""",
                encoding="utf-8",
            )
            meta = read_warp_movie_xml(xml_p)
            shifts = meta.global_shifts_unbinned_px(n_frames=2, original_pixel_size=1.0, start_frame=1)
            self.assertAlmostEqual(shifts[0][0], 0.0, places=5)
            self.assertAlmostEqual(shifts[0][1], 0.0, places=5)
            self.assertAlmostEqual(shifts[1][0], 3.5, places=5)
            self.assertAlmostEqual(shifts[1][1], -0.5, places=5)
            tot_m, _, _ = meta.motion_summary_angst(n_frames=2)
            self.assertAlmostEqual(tot_m, (3.5**2 + 0.5**2) ** 0.5, places=5)

    def test_p6_13_mask_filter_preserves_subdirs_and_rejects_masked_stem_collision(self) -> None:
        """P6-13: mask-filter preserves distinct subdirs for same-name coord files and rejects duplicate masked stems."""
        from warp import boxnet_mask as bm
        from warp.__main__ import build_parser

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "a").mkdir()
            (root / "b").mkdir()
            c_a = root / "a" / "mic01_autopick.star"
            c_b = root / "b" / "mic01_autopick.star"
            write_star_blocks(c_a, [StarBlock("coordinates", ["_rlnCoordinateX", "_rlnCoordinateY"], [{"_rlnCoordinateX": "10", "_rlnCoordinateY": "20"}])])
            write_star_blocks(c_b, [StarBlock("coordinates", ["_rlnCoordinateX", "_rlnCoordinateY"], [{"_rlnCoordinateX": "80", "_rlnCoordinateY": "90"}, {"_rlnCoordinateX": "85", "_rlnCoordinateY": "95"}])])
            # Dummy unrelated mask dir so mask_map is non-empty, while mic01 has no mask (unmasked passthrough)
            mask_dir = root / "masks"
            mask_dir.mkdir()
            from PIL import Image as PILImage
            PILImage.fromarray(np.zeros((16, 16), dtype=np.uint8)).save(str(mask_dir / "other_mic.tif"))

            ap_star = root / "autopick.star"
            write_star_blocks(
                ap_star,
                [
                    StarBlock(
                        "coordinate_files",
                        ["_rlnMicrographName", "_rlnMicrographCoordinates"],
                        [
                            {"_rlnMicrographName": "a/mic01.mrc", "_rlnMicrographCoordinates": str(c_a)},
                            {"_rlnMicrographName": "b/mic01.mrc", "_rlnMicrographCoordinates": str(c_b)},
                        ],
                    )
                ],
            )
            out_dir = root / "out_ok"
            parser = build_parser()
            args = parser.parse_args(["mask-filter", "--i", str(ap_star), "--o", str(out_dir), "--mask-dir", str(mask_dir)])
            self.assertEqual(bm.run_mask_filter(args), 0)
            out_cf = read_star_blocks(out_dir / "autopick.star")["coordinate_files"].rows
            self.assertEqual(len(out_cf), 2)
            p0 = Path(out_cf[0]["_rlnMicrographCoordinates"])
            p1 = Path(out_cf[1]["_rlnMicrographCoordinates"])
            self.assertNotEqual(p0.resolve(), p1.resolve())
            self.assertEqual(len(read_star_blocks(p0)["coordinates"].rows), 1)
            self.assertEqual(len(read_star_blocks(p1)["coordinates"].rows), 2)

            # When a mask DOES match the duplicate stem 'mic01', mask-filter MUST refuse ambiguously reusing it
            PILImage.fromarray(np.zeros((16, 16), dtype=np.uint8)).save(str(mask_dir / "mic01.tif"))
            args2 = parser.parse_args(["mask-filter", "--i", str(ap_star), "--o", str(root / "out_dup"), "--mask-dir", str(mask_dir)])
            with self.assertRaisesRegex(ValueError, "duplicate"):
                bm.run_mask_filter(args2)

    @staticmethod
    def _write_simple_mrc(path: Path, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        if a.ndim == 2:
            nz, ny, nx = 1, a.shape[0], a.shape[1]
        else:
            nz, ny, nx = a.shape
        hdr = bytearray(1024)
        import struct
        struct.pack_into("<10i", hdr, 0, nx, ny, nz, 2, 0, 0, 0, nx, ny, nz)
        struct.pack_into("<3f", hdr, 40, float(nx), float(ny), float(nz))
        struct.pack_into("<3i", hdr, 64, 1, 2, 3)
        hdr[208:212] = b"MAP "
        hdr[212:216] = b"\x44\x41\x00\x00"
        with open(path, "wb") as fh:
            fh.write(hdr)
            fh.write(a.tobytes())

    @staticmethod
    def _read_simple_mrc(path: Path) -> np.ndarray:
        with open(path, "rb") as fh:
            hdr = fh.read(1024)
            import struct
            nx, ny, nz = struct.unpack_from("<3i", hdr, 0)
            data = np.frombuffer(fh.read(nx * ny * nz * 4), dtype=np.float32)
        return data.reshape((nz, ny, nx))

    def test_p6_14_p6_15_import_polish_disambiguates_stacks_and_preserves_optics(self) -> None:
        """P6-14 & P6-15: import-polish keeps distinct same-basename .mrcs and preserves recorded voltage/Cs/Q0/premultiplied."""
        from warp import import_polish as ip
        from warp.__main__ import build_parser

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            warp_dir = root / "warp"
            (warp_dir / "average").mkdir(parents=True)
            movies_dir = root / "movies"
            movies_dir.mkdir()
            (root / "setA").mkdir()
            (root / "setB").mkdir()

            # Valid 4-frame raw movie + average + XML with 200 kV / Cs 2.0 / Q0 0.10
            self._write_simple_mrc(movies_dir / "m01.mrc", np.zeros((4, 16, 16), dtype=np.float32))
            self._write_simple_mrc(warp_dir / "average" / "m01.mrc", np.zeros((16, 16), dtype=np.float32))
            (warp_dir / "m01.xml").write_text(
                """<?xml version="1.0" encoding="utf-8"?>
<Movie>
  <CTF>
    <Param Name="PixelSize" Value="1.0" />
    <Param Name="Cs" Value="2.0" />
    <Param Name="Voltage" Value="200" />
    <Param Name="Amplitude" Value="0.10" />
    <Param Name="Defocus" Value="1.2" />
  </CTF>
</Movie>
""",
                encoding="utf-8",
            )
            # Two distinct .mrcs stacks with identical basename 's.mrcs' and different pixel values
            self._write_simple_mrc(root / "setA" / "s.mrcs", np.full((1, 8, 8), 1.0, dtype=np.float32))
            self._write_simple_mrc(root / "setB" / "s.mrcs", np.full((1, 8, 8), 2.0, dtype=np.float32))

            p_star = root / "in_particles.star"
            write_star_blocks(
                p_star,
                [
                    StarBlock(
                        "optics",
                        [
                            "_rlnOpticsGroup",
                            "_rlnOpticsGroupName",
                            "_rlnVoltage",
                            "_rlnSphericalAberration",
                            "_rlnAmplitudeContrast",
                            "_rlnImagePixelSize",
                            "_rlnImageSize",
                            "_rlnCtfDataAreCtfPremultiplied",
                        ],
                        [
                            {
                                "_rlnOpticsGroup": "1",
                                "_rlnOpticsGroupName": "og1",
                                "_rlnVoltage": "200.0",
                                "_rlnSphericalAberration": "2.0",
                                "_rlnAmplitudeContrast": "0.10",
                                "_rlnImagePixelSize": "1.0",
                                "_rlnImageSize": "8",
                                "_rlnCtfDataAreCtfPremultiplied": "1",
                            }
                        ],
                    ),
                    StarBlock(
                        "particles",
                        ["_rlnImageName", "_rlnMicrographName", "_rlnOpticsGroup"],
                        [
                            {"_rlnImageName": "000001@setA/s.mrcs", "_rlnMicrographName": "m01.mrc", "_rlnOpticsGroup": "1"},
                            {"_rlnImageName": "000001@setB/s.mrcs", "_rlnMicrographName": "m01.mrc", "_rlnOpticsGroup": "1"},
                        ],
                    ),
                ],
            )
            out_dir = root / "out"
            parser = build_parser()
            args = parser.parse_args(
                [
                    "import-polish",
                    "--warp-dir", str(warp_dir),
                    "--movies-dir", str(movies_dir),
                    "--o", str(out_dir),
                    "--in-particles", str(p_star),
                    "--angpix", "1.0",
                    "--dose-per-frame", "1.0",
                ]
            )
            self.assertEqual(ip.run_import_polish(args), 0)

            out_p = read_star_blocks(out_dir / "particles.star")
            o_row = out_p["optics"].rows[0]
            self.assertAlmostEqual(float(o_row["_rlnVoltage"]), 200.0, places=3)
            self.assertAlmostEqual(float(o_row["_rlnSphericalAberration"]), 2.0, places=3)
            self.assertAlmostEqual(float(o_row["_rlnAmplitudeContrast"]), 0.10, places=3)
            self.assertEqual(o_row["_rlnCtfDataAreCtfPremultiplied"], "1")

            out_c = read_star_blocks(out_dir / "corrected_micrographs.star")
            self.assertAlmostEqual(float(out_c["optics"].rows[0]["_rlnVoltage"]), 200.0, places=3)

            # Verify the two stacks resolved to distinct files with distinct pixel contents (1.0 vs 2.0)
            p_rows = out_p["particles"].rows
            s0 = p_rows[0]["_rlnImageName"].split("@", 1)[1]
            s1 = p_rows[1]["_rlnImageName"].split("@", 1)[1]
            self.assertNotEqual(s0, s1)
            self.assertAlmostEqual(float(np.mean(self._read_simple_mrc(Path(s0)))), 1.0, places=4)
            self.assertAlmostEqual(float(np.mean(self._read_simple_mrc(Path(s1)))), 2.0, places=4)

    def test_p6_17_truncated_movie_skipped_with_warning(self) -> None:
        """P6-17: emit_relion_motion_and_ctf_stars skips movies with < 3 frames and warns."""
        import io
        from contextlib import redirect_stderr
        from warp.motion_ctf import emit_relion_motion_and_ctf_stars

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            wmeta = root / "warp_meta"
            (wmeta / "average").mkdir(parents=True)
            movies = root / "raw"
            movies.mkdir()
            rows = []
            for name, nf in (("good1", 5), ("trunc", 2), ("good2", 5)):
                mp = movies / f"{name}.mrc"
                self._write_simple_mrc(mp, np.zeros((nf, 16, 16), dtype=np.float32))
                self._write_simple_mrc(wmeta / "average" / f"{name}.mrc", np.zeros((16, 16), dtype=np.float32))
                (wmeta / f"{name}.xml").write_text("<Movie><CTF><Param Name='Defocus' Value='1.5'/></CTF></Movie>", encoding="utf-8")
                rows.append({"_rlnMicrographMovieName": str(mp), "_rlnOpticsGroup": "1"})

            opt_blk = StarBlock(
                "optics",
                ["_rlnOpticsGroup", "_rlnMicrographOriginalPixelSize", "_rlnVoltage"],
                [{"_rlnOpticsGroup": "1", "_rlnMicrographOriginalPixelSize": "1.0", "_rlnVoltage": "300.0"}],
            )
            err_buf = io.StringIO()
            with redirect_stderr(err_buf):
                corr_star, ctf_star, _, _ = emit_relion_motion_and_ctf_stars(
                    movie_rows=rows,
                    in_optics=opt_blk,
                    warp_meta_dir=wmeta,
                    out_dir=root / "out",
                    bin_factor=1.0,
                    dose_per_frame=1.0,
                    pre_exposure=0.0,
                    gain_path="",
                    defect_path="",
                    eer_grouping=1,
                    start_frame=1,
                    write_pdf=False,
                )
            self.assertIn("Skipping truncated movie", err_buf.getvalue())
            corr_rows = read_star_blocks(corr_star)["micrographs"].rows
            self.assertEqual(len(corr_rows), 2)
            self.assertFalse(any("trunc" in r["_rlnMicrographName"] for r in corr_rows))



if __name__ == "__main__":
    unittest.main()
