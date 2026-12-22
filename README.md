# RELION-5 Neon

**RELION-5 Neon (`v5.0.6`)** is a performance-optimized fork of **RELION 5.1.1** (`3dem/relion` `ver5.1` @ `e7823d26`) for **single-particle analysis (SPA)** and **cryo-electron tomography / subtomogram averaging (Cryo-ET / STA)** on NVIDIA workstations (`sm_75` Turing, `sm_86` Ampere, `sm_89` Ada Lovelace, `sm_120` Blackwell). It targets the same algorithms and Gold-Standard half-set separation as Stock RELION 5.1.1 and reproduces matching results across our public validation datasets (with TF32 used only for coarse pre-scoring followed by FP32 rescoring, FP64 precision in M-step and utility GPU engines, and 6 opt-out cryo-ET bug fixes).

**Quick Links:** [SPA User Guide](docs/SPA_USER_GUIDE.md) | [Cryo-ET / STA User Guide](docs/STA_USER_GUIDE.md) | [Benchmarks (12 Figures)](docs/BENCHMARKS.md) | [Build & Install](docs/BUILD_AND_INSTALL.md) | [NFS / SLURM Cache](docs/STORAGE_AND_SLURM_CACHE.md) | [Zenodo Archive (`10.5281/zenodo.25421024`)](https://doi.org/10.5281/zenodo.25421024)

---

## Scope & Validation Status

| Workflow | Status (`v5.0.6`) | Validation Scope & User Notes |
|---|---|---|
| **Single-Particle Analysis (SPA)** | **Validated on public SPA benchmarks** (`v5.0.0-v5.0.6`) | `1,571 / 1,579` passing public runs across 3 EMPIAR datasets (`80S`, `Beta-Gal`, `Spliceosome`), 5 workstations, 10 GPUs, and 4 NVIDIA generations; `0` CUDA `compute-sanitizer` and Host ASan/UBSan errors and zero measured regression on converged SPA canaries in `v5.0.6`. |
| **Cryo-ET / STA** | **Hardened in `v5.0.6` (opt-in `--gpu` for Jaz utilities)** | Full STA audit, bug-fix, sanitizer hardening, and GPU/CPU acceleration, benchmarked across 5 workstations on 2 public datasets (**EMPIAR-10164** `C6` HIV-1 Gag VLPs & **EMPIAR-10045** `C1` yeast 80S). GPU execution on the 5 Jaz STA binaries requires passing `--gpu` explicitly, and every STA engine provides `RELION_TOMO_*=0\|1\|2` live self-checks plus `RELION_TOMO_STOCK_BUG_COMPAT=1`. Validate a first run with `=2` on new tomography datasets and report edge cases. |
| **Helical Reconstruction** | **Not yet tested** | Not yet benchmarked or validated in RELION-5 Neon. |

> **GUI & Stock Interop:** Audited FLTK GUI for both SPA and `relion --tomo` (`Neon` tabs, `LC_NUMERIC=C`, slow-storage NVMe cache controls) with **`38/38` (`22/22` SPA + `16/16` Tomo-mode)** tested default `job.star` files opening with 0 warnings in untouched Stock RELION 5.1.1, **`17.89M`** Catch2 unit assertions passing across all 4 NVIDIA architectures, and **`0`** Neon GPU OOMs across the test matrix.
>
> **Maintainer & Attribution:** Maintained by **Ole Unseld** (`ole.unseld@ki.se`, LabBMH) and developed/audited using **Google Antigravity (`agy`) / Gemini Neon**. Built on [`3dem/relion`](https://github.com/3dem/relion) (`ver5.1`, GPL-2.0) with major optimizations adapted from [`genisvalentin/relion`](https://github.com/genisvalentin/relion) (`relion-opt-v16`, `feature/cpu-polishing` & PR #2, GPL-2.0) and [`moritztng/tt-cryo`](https://github.com/moritztng/tt-cryo) (GPL-2.0).

![RELION-5 Neon SPA Benchmark Summary](docs/benchmarks/fig1_headline_speedups.png)

---

## What Changes for Users? (Start Here)

- **For Single-Particle Analysis -> [`docs/SPA_USER_GUIDE.md`](docs/SPA_USER_GUIDE.md)**:
  - **Default ON**: Grow-on-demand dynamic VRAM slab allocator (no startup pre-allocation or `--free_gpu_memory` tuning needed, `0` OOMs up to `512^3 + Blush`), compact 3D device back-projectors (`-2.0/-2.1 GiB/GPU` on 3-body `360^3`), compact Multi-Body host masks (`-97.5%` mask RAM / `-39%` total HWM), batched 2D/3D GPU E/M engines, multi-core CPU Bayesian Polishing, persistent `/dev/shm` Blush & Topaz daemons, and persistent local NVMe caching for NFS/NAS (`RELION_LOCAL_CACHE_DIR`).
  - **Opt-in `--gpu` & `--j` flags**: Opt-in `--gpu` added to `MotionCorr (--use_own)` (FP32-FFT / FP64-math matching Stock CPU), `Extract`, `CtfRefine`, `Polish`, `Subtract`, `Reconstruct` / `ExternalReconstruct`, `MaskCreate`, `PostProcess`, and `LocalRes` (double-precision FP64 GPU engines; zero CUDA calls if `--gpu` is omitted); `--j` threading added across preprocessing and post-processing utilities; opt-in algorithmic extensions (`--per_particle_scale`, `--dynamic_automask`, `--focused_mask`, `--reg_defocus_sigma`, `--class3d_early_stop_*`, `--auto_scratch`).
- **For Cryo-ET / Subtomogram Averaging -> [`docs/STA_USER_GUIDE.md`](docs/STA_USER_GUIDE.md)**:
  - **Default ON**: Mode A (2D tilt-series stacks) & Mode B (3D pseudo-subtomograms) `relion_refine[_mpi]` GPU & I/O engines (`4.0x-14.5x` vs Stock, `T > 256`/`512` wide-shift OOM fixes, `.mrc`+`.mrcs` NVMe cache), dynamic `AlignTiltSeries` MPI work-stealing, multi-GPU CryoCARE prediction sharding, and fixes for 6 upstream Stock 5.1.1 Category B cryo-ET math bugs (with `RELION_TOMO_STOCK_BUG_COMPAT=1` escape hatch).
  - **Opt-in `--gpu` flags**: CUDA engines added to all 5 Jaz STA binaries (`reconstruct_tomogram` WBP/Fourier, `subtomo`, and FP64 GPU engines for `reconstruct_particle` `O(b^2*N)` plane-slab down to 11 GiB VRAM, `refine_ctf`, and `align/polish`) plus shared `MotionCorr`, `MaskCreate`, `PostProcess`, and `LocalRes`, exposed in `relion --tomo`.

---

## Summary Benchmarks (Public EMPIAR Datasets)

Measured on **`2x RTX 4090 + 24C CPU`** vs untouched Stock RELION 5.1.1 (Blush at stock `FP32`). Real-world speedups vary with dataset size, box size, GPU tier, CPU cores, and storage; see [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) for all **5 workstations / 6 GPU tiers / 4 NVIDIA generations**, all **23 SPA stages**, all **12 figures**, and Gold-Standard parity checks (`3.25946 A` 80S SPA, `3.32308 A` EMPIAR-10164 STA, Half-2 corruption canaries, and `> 6.0 A` null controls).

### Single-Particle Analysis (SPA)

| Core SPA Job | Public Dataset | Stock 5.1.1 | Neon `v5.0.4/v5.0.5` | Speedup | Parity / Memory Note |
|---|---|---:|---:|---:|---|
| **`Class2D VDAM` (`K=100`, 200 it)** | EMPIAR-10028 80S (105k) | `25.0 m` | **`1.8 m`** (2-GPU) | **`13.86x`** | 2-GPU (`108.0 s`) beats 1-GPU across all 2-GPU hosts |
| **`InitialModel K=3` (1-GPU, 200 it)** | EMPIAR-10028 / 10204 | `59.3 m` | **`6.1 m`** | **`9.65x`**\* | Branch-matched: `5.4x-8.3x` 80S; `9.1x-16.3x` Beta-Gal |
| **`Refine3D` Std / + Blush (FP32)** | EMPIAR-10028 80S (105k) | `134.5` / `329.3 m` | **`12.8`** / **`22.5 m`** | **`10.50x`** / **`14.64x`** | Matching `3.25946 A` Stock PP; Blush RAM `256 -> 84 GiB` |
| **`Multi-Body` (`360^3`)** | EMPIAR-10028 80S | `28.3 m` (2-body) | **`5.1 m`** | **`5.60x`** | `v5.0.5`: `-39%` host HWM & `-2.0/-2.1 GiB/GPU` VRAM (3-body) |
| **`Refine3D` `512^3` + Blush** | EMPIAR-10028 (`512^3`) | `17.8 m` | **`2.1 m`** | **`8.66x`** | Fits `20-24 GiB` (`0` OOMs); `-64%` host RAM on 2x Blackwell |
| **`Reconstruct --pad 3` (`1083^3` FP64)** | EMPIAR-10028 80S | `724.6 s` (`v5.0.2`) | **`45.1 s`** | **`16.05x`** | FP64 slab/pencil (`r = 1.000000000000`), `0` OOMs to 11G |
| **`Polish Apply` (CPU / 2-GPU MPI)** | EMPIAR-10204 Beta-Gal | `225.6 s` | **`15.4`** / **`15.5 s`** | **`14.61x`** / **`14.58x`** | 2-GPU FP64 beats CPU on 4/5 hosts; `CC = 0.999994` |

*\*80S `InitialModel K=3` shows a bimodal bifurcation after iter ~85 in both Stock and Neon; branch-matched speedups are `5.40x-8.25x` on 80S and `9.1x-16.3x` on Beta-Gal (see [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)).*

### Cryo-ET / Subtomogram Averaging (STA, New in `v5.0.5`)

| Core Cryo-ET / STA Job | Public Dataset | Stock 5.1.1 | Neon `v5.0.5` | Speedup | 5-Workstation Range / Parity |
|---|---|---:|---:|---:|---|
| **`ReconstructTomogram --gpu` (WBP, 5 split)** | EMPIAR-10164 | `146.0 s` | **`39.0 s`** | **`3.74x`** | `3.32x-4.00x` (`4.17x` `EMPIAR-10045`), `CC = 1.0000000` |
| **`Subtomo --stack2d --gpu` (30.6k / 9.1k)** | EMPIAR-10164 | `27.4 m` / `246 s` | **`36.4 s`** / **`12.2 s`** | **`45.20x`** / **`20.26x`** | `13.2x-64.9x` across 5 hosts (`6.22x` `EMPIAR-10045`) |
| **`Refine3D` Mode A (bin-1 `192px` / bin-6 `30.6k`)** | EMPIAR-10164 | `265 s` / `28.5 m` | **`27.3 s`** / **`5.7 m`** | **`9.72x`** / **`5.01x`** | `1.66x-1.99x` vs `v5.0.4`; `7.48x` `C1` `EMPIAR-10045` |
| **`Class3D K=6` / `InitialModel` / `Wide T=515`** | EMPIAR-10164 | `334` / `202` / `110 s` | **`37.8`** / **`13.9`** / **`8.0 s`** | **`8.83x`** / **`14.52x`** / **`13.79x`** | Mode B 3D pseudo-subtomos `4.01x` (`CC = 0.9999999`) |
| **`ReconstructParticle --gpu` (`b=512 C6`, `job025`/`job078`)** | EMPIAR-10164 | `439.7` / `433.3 s` | **`54.4`** / **`55.2 s`** | **`8.08x`** / **`7.86x`** | `6.60x-14.73x` across 5 hosts; matching `3.98769 A` / `3.32308 A` |
| **`CtfRefine --gpu` (`b=512`, full)** | EMPIAR-10164 | `13.3 m` | **`99.0 s`** | **`8.07x`** | `5.98x-15.11x` across 5 hosts; matching `3.86866 A` Stock PP |
| **`Align / Polish --gpu` (`b=512`, 5 tomos)** | EMPIAR-10164 | `157.7 m` | **`3.7 m`** | **`42.69x`** | `28.6x-42.7x` across 4 hosts; matching `3.6507 A` Stock PP |
| **`LocalRes --gpu` (`192px`)** | EMPIAR-10164 | `304.1 s` | **`2.51 s`** | **`121.2x`** | `CC = 1.0000000`, `max_abs_diff = 0.0` |

<details>
<summary><b>Click to expand: Cryo-ET / STA Pipeline Figure (<code>fig11_v505_sta_pipeline.png</code>)</b></summary>

![RELION-5 Neon v5.0.5 Cryo-ET STA Pipeline Speedups](docs/benchmarks/fig11_v505_sta_pipeline.png)

</details>

---

## Quick Install & Validation

See [`docs/BUILD_AND_INSTALL.md`](docs/BUILD_AND_INSTALL.md) for Linux prerequisite commands (`apt` / `dnf`, CUDA 12.4+), multi-arch cluster builds (`--cuda-arch "75;86;89;120"`), and validation steps. Both commands below check prerequisites upfront, auto-detect GPUs, compile with `-O3 -march=native` (and `Ninja` if available), run all Catch2 tests, and run the SPA + STA smoke test:

```bash
# Core RELION-5 Neon only (SPA + Cryo-ET/STA + relion_neon_diag)
git clone https://github.com/LabBMH/relion-5-neon.git && cd relion-5-neon && ./scripts/install_relion_neon.sh

# Core RELION-5 Neon + all out-of-process companion tools (Blush daemon, CTFFIND 5.0.2, Topaz, pyem, SideSplitter GPU, spIsoNet, RECOVAR)
git clone https://github.com/LabBMH/relion-5-neon.git && cd relion-5-neon && ./scripts/install_relion_neon.sh --with-tools
```

<details>
<summary><b>Click to expand: Manual CMake Multi-Arch Build Commands</b></summary>

```bash
git clone https://github.com/LabBMH/relion-5-neon.git
cd relion-5-neon && mkdir build && cd build

# Unified multi-architecture CUDA build (add 120 for Blackwell with CUDA 12.8+)
cmake .. \
  -DCUDA=ON -DCUDA_ARCH="75;86;89" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_FLAGS_RELEASE="-O3 -march=native" \
  -DCMAKE_CXX_FLAGS_RELEASE="-O3 -march=native" \
  -DBUILD_TESTS=ON

make -j$(nproc)
./bin/tests                              # 17,892,091 Catch2 assertions across 23 test cases
../neon_tools/verify_relion_neon.sh      # Optional fast GPU/MPI/SPA+STA node smoke test
```

</details>

---

## Documentation Map & Branches

### User Guides
- [**SPA User Guide**](docs/SPA_USER_GUIDE.md): Job-by-job SPA flags (`--gpu`, `--j`, opt-in algorithms), GUI tabs, CLI recipes, companion tools, and self-checks.
- [**Cryo-ET / STA User Guide**](docs/STA_USER_GUIDE.md): Job-by-job STA flags (5 Jaz `--gpu` utilities, CryoCARE multi-GPU, Mode A/B `relion_refine`), Tomo GUI, 6 upstream Stock bug fixes, and validation checklist.
- [**Opt-In Algorithmic Extensions**](docs/OPT_IN_ALGORITHMS.md): Formulations and EMPIAR-10028 validation for `--per_particle_scale`, `--reg_defocus_sigma`, `--dynamic_automask`, `--focused_mask`, and `--class3d_early_stop_*`.

### Installation, Storage & Tuning
- [**Build & Installation Guide**](docs/BUILD_AND_INSTALL.md): Multi-arch CUDA compilation, `neon_tools/` recipes, and smoke tests.
- [**Slow-Storage (NFS / NAS) & SLURM Cache Guide**](docs/STORAGE_AND_SLURM_CACHE.md): Persistent source-mirrored NVMe cache (`RELION_LOCAL_CACHE_DIR`), async checkpoints, stage-out, and SLURM prolog/epilog design.
- [**Performance Tuning & HPC Guide**](docs/PERFORMANCE_TUNING.md): Recommended `--j`, `--pool`, multi-GPU MPI vs single-process VDAM threading, and SLURM cgroup/affinity settings.

### Engineering, Benchmarks & Provenance
- [**Benchmarks & Gold-Standard Verification**](docs/BENCHMARKS.md): Complete 23-stage SPA + 5-workstation STA benchmark report, all 12 figures, Gold-Standard canaries, and [`version_history.json`](docs/benchmarks/version_history.json).
- [**Technical Overview**](docs/TECHNICAL_OVERVIEW.md): Subsystem-by-subsystem internals and the full `RELION_*=0|1|2` toggle reference.
- [**Real-World Issues, Fixes & Roadmap**](docs/ISSUES_AND_BOTTLENECKS.md): Bugs fixed across 5 workstations and measured `v5.1+` bottlenecks.
- [**Attribution & Licensing**](ATTRIBUTION.md) | [**Changelog**](CHANGELOG.md) | [**Contributing**](CONTRIBUTING.md)

**Branches:** `main` (validated `v5.0.6` release) | `dev` (active integration) | `upstream-ver5.1` (untouched `3dem/relion` `e7823d26` baseline for `git diff upstream-ver5.1..main -- src/`).

---

## Citations & Licensing

RELION-5 Neon core executables are licensed under **GPL-2.0-or-later** ([`LICENSE`](LICENSE) / [`COPYING`](COPYING)), matching upstream `3dem/relion` and preserving all upstream author credits ([`AUTHORS`](AUTHORS)). Companion recipes under `neon_tools/` retain their verbatim upstream licenses ([`neon_tools/README.md`](neon_tools/README.md)).

If you use **RELION-5 Neon** in your research, please cite upstream **RELION** and every original tool or method used in your workflow (complete DOIs in [`ATTRIBUTION.md`](ATTRIBUTION.md) and [`CITATION.cff`](CITATION.cff)).

<details>
<summary><b>Click to expand: Full Tool, Method, Dataset Citations & Prior-Art Notice</b></summary>

- **RELION Core & Methods** (`3dem/relion`): [Scheres (2012)](https://doi.org/10.1016/j.jsb.2012.09.006); [Chen et al. (2013)](https://doi.org/10.1016/j.ultramic.2013.06.004); [Bai et al. (2015)](https://doi.org/10.7554/eLife.11182); [Kimanius et al. (2016)](https://doi.org/10.7554/eLife.18722); [Zivanov et al. (2018)](https://doi.org/10.7554/eLife.42166); [Nakane et al. (2018)](https://doi.org/10.7554/eLife.36861); [Zivanov et al. (2019)](https://doi.org/10.1107/S205225251801463X); [Zivanov et al. (2020)](https://doi.org/10.1107/S2052252520000081); [Kimanius et al. (2021)](https://doi.org/10.1042/BCJ20210708); [Burt et al. (2024)](https://doi.org/10.1002/2211-5463.13873).
- **Companion Tools**: **Blush** ([Kimanius et al., 2024](https://doi.org/10.1038/s41592-024-02304-8)); **CTFFIND5/4** ([Elferich et al., 2024](https://doi.org/10.7554/eLife.97227); [Rohou & Grigorieff, 2015](https://doi.org/10.1016/j.jsb.2015.08.008)); **Topaz** ([Bepler et al., 2019](https://doi.org/10.1038/s41592-019-0575-8); [Lovestam & Scheres, 2022](https://doi.org/10.1039/d2fd00034b)); **UCSF pyem** ([Asarnow et al., 2019](https://doi.org/10.5281/zenodo.3576630)); **SIDESPLITTER** ([Ramlaul et al., 2020](https://doi.org/10.1016/j.jsb.2020.107545)); **spIsoNet** ([Liu et al., 2025](https://doi.org/10.1038/s41592-024-02505-1)); **RECOVAR** ([Gilles & Singer, 2025](https://doi.org/10.1073/pnas.2419140122)); **3DFSC / Sphericity / SCF\* / Orientation Diagnostics** ([Wadell, 1935](https://doi.org/10.1086/624298); [Tan et al., 2017](https://doi.org/10.1038/nmeth.4347); [Baldwin & Lyumkis, 2020](https://doi.org/10.1016/j.pbiomolbio.2019.09.002), [2021](https://doi.org/10.1016/j.pbiomolbio.2020.06.003); [Peretroukhin et al., 2026](https://doi.org/10.64898/2026.08.11.744264)).
- **Upstream Open-Source Optimizations**: Genis Valentin & contributors ([`genisvalentin/relion`](https://github.com/genisvalentin/relion), `relion-opt-v16`, `feature/cpu-polishing` & PR #2); Moritz Thüning & contributors ([`moritztng/tt-cryo`](https://github.com/moritztng/tt-cryo)).
- **Public Benchmark Datasets**: **EMPIAR-10028** ([Wong et al., 2014](https://doi.org/10.7554/eLife.03080)), **EMPIAR-10204** ([Kato et al., EMD-6840](https://doi.org/10.6019/EMPIAR-10204)), **EMPIAR-10180** ([Plaschka et al., 2017](https://doi.org/10.1038/nature22799)), **EMPIAR-10164** ([Schur et al., 2016](https://doi.org/10.1126/science.aaf9620); Zenodo `10.5281/zenodo.11068319`), and **EMPIAR-10045** ([Bharat & Scheres, 2016](https://doi.org/10.1038/nprot.2016.124)).
- **Prior Art & Trademarks**: Opt-in extensions (`--per_particle_scale`, `--dynamic_automask`, `--focused_mask`, `--reg_defocus_sigma`, `relion_neon_diag orient`) are independent clean-room GPL-2.0-or-later implementations for RELION's Bayesian framework drawing conceptual inspiration from the broader cryo-EM literature, including CryoSPARC ([Punjani et al., 2017](https://doi.org/10.1038/nmeth.4169), [2020](https://doi.org/10.1038/s41592-020-00990-8)) and Warp ([Tegunov & Cramer, 2019](https://doi.org/10.1038/s41592-019-0580-y)). See [`ATTRIBUTION.md`](ATTRIBUTION.md) for full details. *CryoSPARC* is a trademark of Structura Biotechnology Inc.; RELION-5 Neon is an independent open-source project and is not affiliated with, endorsed by, or sponsored by Structura Biotechnology Inc.

</details>
