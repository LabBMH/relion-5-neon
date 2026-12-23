# -*- coding: utf-8 -*-
"""RELION-5 Neon Diagnostics & Curation Package (GPL-2.0-or-later clean-room).

Provides fast, VRAM-safe, clean-room implementations of cryo-EM diagnostics:
- ``scale``: per-particle scale statistics, 1D EM-GMM curation & comparisons
- ``orient``: 3DFSC, cFAR, tFAR / Relative Signal, Wadell Sphericity,
  Baldwin & Lyumkis SCF / SCF*, tilt simulation & Friedel-ASU rebalancing
- ``class3d``: multi-iteration Class3D convergence, trajectory/population ESS,
  Markov transition matrix & sharp ``--skip_align`` single-iteration ESS bounds
- ``ctf``: defocus, astigmatism, optics-group & robust Huber 2D tilted-ice plane fits

This program is free software; you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation; either version 2 of the License, or
(at your option) any later version.
"""

__version__ = "1.0.0-neon-b"
__all__ = ["__version__"]
