# -*- coding: utf-8 -*-
# SPDX-License-Identifier: GPL-2.0-or-later
"""Regression tests for NEON-S2-16 edge cases in neon_diag (0-finite scale/CTF, 0-row class3d, NaN half-maps)."""

from __future__ import annotations

import argparse
import tempfile
import unittest
from pathlib import Path

import mrcfile
import numpy as np

from neon_diag._device import ComputeContext, resolve_device
from neon_diag.cmd_class3d import run_class3d_command
from neon_diag.cmd_ctf import run_ctf_command
from neon_diag.cmd_scale import run_scale_command
from neon_diag.fsc3d import compute_3dfsc


class TestNeonDiagEdgeCases(unittest.TestCase):
    def _cpu_ctx(self) -> ComputeContext:
        return resolve_device("cpu", threads=1)

    def test_scale_og_zero_finite_does_not_raise_keyerror(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            star = Path(td) / "particles.star"
            star.write_text(
                "\ndata_particles\n\nloop_\n"
                "_rlnCtfScalefactor #1\n_rlnOpticsGroup #2\n"
                "1.0 1\n1.1 1\n0.9 1\nnan 2\nnan 2\n",
                encoding="utf-8",
            )
            args = argparse.Namespace(
                input=str(star),
                column=None,
                passthrough=None,
                per_optics_group=False,
                log_scale=False,
                min_delta_bic=10.0,
                min_ashman_d=2.0,
                min_weight=0.01,
                compare=None,
                compare_column=None,
                compare_passthrough=None,
                filter_out=None,
                passthrough_out=None,
                min_scale=None,
                max_scale=None,
                force=False,
                plot=None,
                json=str(Path(td) / "scale.json"),
            )
            rc = run_scale_command(args, self._cpu_ctx())
            self.assertEqual(rc, 0)

    def test_ctf_zero_rows_and_all_nan_maxres_do_not_raise_keyerror(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            for name, body in (
                ("empty.star", ""),
                ("nan_maxres.star", "15000.0 14800.0 30.0 nan 1\n16000.0 15800.0 20.0 nan 1\n"),
            ):
                star = Path(td) / name
                star.write_text(
                    "\ndata_particles\n\nloop_\n"
                    "_rlnDefocusU #1\n_rlnDefocusV #2\n_rlnDefocusAngle #3\n"
                    "_rlnCtfMaxResolution #4\n_rlnOpticsGroup #5\n" + body,
                    encoding="utf-8",
                )
                args = argparse.Namespace(
                    input=str(star),
                    passthrough=None,
                    coord_apix=None,
                    apix=None,
                    fit_planes=False,
                    min_particles_per_mic=15,
                    huber_delta=0.0,
                    filter_out=None,
                    passthrough_out=None,
                    min_defocus=None,
                    max_defocus=None,
                    max_astigmatism=None,
                    max_ctf_res=None,
                    max_plane_residual=None,
                    plot=None,
                    json=str(Path(td) / f"{name}.json"),
                )
                rc = run_ctf_command(args, self._cpu_ctx())
                self.assertEqual(rc, 0)

    def test_class3d_zero_row_data_star_does_not_raise_indexerror(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            for it in (1, 2):
                (d / f"run_it{it:03d}_data.star").write_text(
                    "\ndata_particles\n\nloop_\n_rlnClassNumber #1\n_rlnMaxValueProbDistribution #2\n",
                    encoding="utf-8",
                )
            args = argparse.Namespace(
                dir=str(d),
                input=None,
                inputs=None,
                data_stars=None,
                model_star=None,
                optimiser_star=None,
                window=5,
                force_skip_align_ess=False,
                select_classes=None,
                out=None,
                min_stability=None,
                min_pmax=None,
                plot=None,
                json=str(d / "c3d.json"),
            )
            rc = run_class3d_command(args, self._cpu_ctx())
            self.assertEqual(rc, 0)

    def test_fsc3d_rejects_nan_half_map_with_value_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            rng = np.random.default_rng(0)
            v1 = rng.normal(0.0, 1.0, size=(16, 16, 16)).astype(np.float32)
            v2 = v1.copy()
            v1[3, 4, 5] = np.nan
            h1 = d / "half1.mrc"
            h2 = d / "half2.mrc"
            for p, v in ((h1, v1), (h2, v2)):
                with mrcfile.new(str(p), overwrite=True) as fh:
                    fh.set_data(v)
                    fh.voxel_size = (2.0, 2.0, 2.0)
            with self.assertRaises(ValueError):
                compute_3dfsc(str(h1), str(h2), self._cpu_ctx(), apix=2.0)


if __name__ == "__main__":
    unittest.main()
