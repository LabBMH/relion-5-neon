# RELION-5 Neon

**RELION-5 Neon (`v5.1.0`)** is a performance-optimized fork of **RELION 5.1.1** (`3dem/relion` `ver5.1` @ `e7823d26`) delivering GPU and CPU acceleration across **single-particle analysis (SPA)**, **helical reconstruction**, **cryo-electron tomography / subtomogram averaging (Cryo-ET / STA)**, and **CPU-only systems** (`-DCUDA=OFF` or omitting `--gpu`) on NVIDIA GPUs (`sm_75` Turing, `sm_86` Ampere, `sm_89` Ada Lovelace, `sm_120` Blackwell) and multi-core x86-64 CPUs (3-tier runtime **AVX-512 / AVX2+FMA / scalar** dispatch), plus license-isolated out-of-process **Warp / WarpTools** integration. It preserves Stock RELION 5.1.1's Bayesian framework and Gold-Standard half-set separation across 8 public EMPIAR datasets (TF32 used only for coarse pre-scoring followed by FP32 rescoring, FP64 M-steps and GPU utilities, and opt-out upstream bug fixes).

**Quick Links:** [SPA Guide](docs/SPA_USER_GUIDE.md) | [Helical Guide](docs/HELICAL_USER_GUIDE.md) | [Cryo-ET / STA Guide](docs/STA_USER_GUIDE.md) | [Benchmarks (18 Figures)](docs/BENCHMARKS.md) | [Build & Install](docs/BUILD_AND_INSTALL.md) | [NFS / SLURM Cache](docs/STORAGE_AND_SLURM_CACHE.md) | [Changelog](CHANGELOG.md) | [Zenodo Archive (`10.5281/zenodo.25616100`)](https://doi.org/10.5281/zenodo.25616100)

![RELION-5 Neon SPA Benchmark Summary](docs/benchmarks/fig1_headline_speedups.png)

## Workflow Overview

| Workflow | Key Capabilities & Validation Summary |
|---|---|
| **Single-Particle Analysis (SPA) + Out-of-Process Warp** | Dynamic 3-tier grow-on-demand VRAM slab pool (O(1) segregated free lists, `0` OOMs up to `512^3 + Blush`, no `--free_gpu_memory` tuning), batched 2D/3D GPU E/M engines, FP64 GPU M-step & Z-slab backprojection down to `11 GiB`, per-body GPU Multi-Body + compact masks, combined GPU `CtfRefine --fit_defocus --fit_bfacs`, native GPU `Class3D --skip_rotate`, `/dev/shm` Blush & Topaz daemons, and isolated GPL-3.0 Warp/WarpTools integration (`relion_warp`). Validated on **EMPIAR-10028**, **10204**, and **10180**. |
| **Helical Reconstruction (GPU + CPU)** | Unlocked helical `Class2D` EM/VDAM (`18.5x` lower VRAM), helical `Class3D` & `Refine3D` (`8.57x` converged TMV, seeded `4.57-4.65 A`, `CC=0.99958`), 3D helical VDAM GPU M-step, FP64 GPU/OpenMP `--helix` extraction (`13.1x`), single-upload GPU `relion_helix_toolbox --impose`/`--search` (`11.88x`), lock-free `helix_inimodel2d`, and 5 upstream helical bug fixes (`RELION_HELIX_STOCK_BUG_COMPAT=0\|1`). Validated on **EMPIAR-10020**, **10230**, and **10019**. |
| **Cryo-ET / STA (GPU + CPU)** | Opt-in `--gpu` engines across all 5 Jaz STA binaries (`reconstruct_tomogram` `20.4x`, `subtomo` up to `64.9x`, `reconstruct_particle` `11.3x` FP64 plane-slab, `refine_ctf` `25.3x`, `align/polish` `54.56x` Ozaki FP64), native Mode A GPU `Class3D --skip_align` (`8.13x`), streaming `tomo_bin_stack` / single-slice `tomo_catalogue_tomos` (`2.6x-17.8x` lower RSS), CPU-only STA SIMD, LPT+SHM MPI work-stealing, multi-GPU CryoCARE sharding, and 6 upstream cryo-ET math fixes. Validated on **EMPIAR-10164** (`C6`, `3.323 A`) & **EMPIAR-10045** (`C1`). |
| **CPU-Only 3-Tier SIMD (`-DCUDA=OFF` / No `--gpu`)** | Runtime **AVX-512 / AVX2+FMA / scalar** dispatch (zero global `-mavx*` flags; `0` leaked `%zmm`/`%ymm` symbols; verified `0 SIGILL` on AVX2-only Core i7-7700K) across all `relion_refine` modes (`1.9x-12.5x`, `17.5x` 24-core scaling), SIMD 3D trilinear projector (`3.15x` aligned `Class3D`, `CC=1.0`), `relion_reconstruct` (`4.0x`), `PostProcess`, `AutoPick`, `LocalSym`, Helical CPU, and STA CPU. |

## Quick Install & Validation

See [`docs/BUILD_AND_INSTALL.md`](docs/BUILD_AND_INSTALL.md) for Linux prerequisites (`apt`/`dnf`, CUDA 12.4+), multi-arch cluster builds (`--cuda-arch "75;86;89;120"`), and SYCL notes. The installer checks prerequisites upfront, auto-detects GPUs, compiles with `-O3 -march=native` (`Ninja` when available), runs all CTest suites, and executes the SPA + STA node smoke test:

```bash
# Core RELION-5 Neon only (SPA + Helical + Cryo-ET/STA + relion_neon_diag)
git clone https://github.com/LabBMH/relion-5-neon.git && cd relion-5-neon && ./scripts/install_relion_neon.sh

# Core RELION-5 Neon + all 8 out-of-process companion tools (Blush, CTFFIND 5.0.2, Topaz, pyem, SideSplitter GPU, spIsoNet, RECOVAR, Warp)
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
  -DCMAKE_C_FLAGS_RELEASE="-O3 -DNDEBUG -march=native" \
  -DCMAKE_CXX_FLAGS_RELEASE="-O3 -DNDEBUG -march=native" \
  -DBUILD_TESTS=ON

make -j$(nproc)
ctest --output-on-failure                # Full CTest suite (CPU/GPU Catch2, MPI, and CLI regressions)
../neon_tools/verify_relion_neon.sh      # Optional fast GPU/MPI/SPA+STA node smoke test
```

</details>

## Summary Benchmarks vs Stock RELION 5.1.1

Measured on **`2x RTX 4090 + 24C CPU`** vs untouched Stock RELION 5.1.1 (Blush at stock `FP32`). See [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) for all **18 figures** (SPA, Helical, CPU-Only SIMD, Warp, Cryo-ET/STA, and 5-workstation / 6-GPU / 4-architecture tables) and [`CHANGELOG.md`](CHANGELOG.md) for release-by-release history.

### Single-Particle Analysis (SPA)

| Job | Public Dataset | Stock 5.1.1 | RELION-5 Neon | Speedup | Gold-Standard Parity / Notes |
|---|---|---:|---:|---:|---|
| **`MotionCorr --use_own --gpu`** | EMPIAR-10204 Beta-Gal (24 mov) | `93.9 s` | **`6.12 s`** (2-GPU) | **`15.34x`** | Dual-stream pinned pipeline (`6.39 s` 1-GPU); `22.46x` MPI async |
| **`Class2D VDAM`** (`K=100`, 200 it) | EMPIAR-10028 80S (105k) | `25.0 m` | **`1.8 m`** (`109.7 s`, 2-GPU) | **`13.66x`** | 1-GPU `119.3 s` / 2-GPU `109.7 s`; ACS-safe P2P broadcast |
| **`InitialModel K=3`** (1-GPU, 200 it) | EMPIAR-10028 / 10204 | `59.3 m` | **`6.1 m`** | **`9.65x`**\* | Branch-matched: `5.4x-8.3x` 80S; `9.1x-16.3x` Beta-Gal |
| **`Refine3D` Std / + Blush (FP32)** | EMPIAR-10028 80S (105k) | `134.5` / `329.3 m` | **`13.3`** / **`21.4 m`** | **`10.10x`** / **`15.37x`** | Full convergence (`799.4 s` / `1,285.5 s`); exact `3.259 A` / `3.216 A` Stock PP (`0 / 105,247` swaps) |
| **`Multi-Body`** (2-Body `360^3`, 5 it) | EMPIAR-10028 80S | `28.3 m` | **`2.8 m`** (`170.4 s`) | **`9.97x`** | Exact `3.627 A` / `3.859 A` Stock PP; `-97.5%` body mask RAM |
| **`Class3D --skip_align`** (CPU-Only) | EMPIAR-10028 80S (`10k K=4`) | `173.4 s` (full) / `39.4 s` (`--ini_high 6`) | **`13.9 s`** / **`27.9 s`** (AVX-512) | **`12.45x`** / **`1.41x`** | Full 3-tier SIMD CPU engine; `CC = 1.000000000000` |
| **`Reconstruct --pad 3`** (`1083^3` FP64) | EMPIAR-10028 80S | `724.6 s` (CPU M-step) | **`36.0 s`** | **`20.13x`** | 100% GPU Z-slab down to `11 GiB` (`25.4-28.5 s` on `11-16 GiB`, `r = 1.0`) |
| **`Subtract --gpu` / `LocalRes --gpu`** | EMPIAR-10028 80S (`360^3`) | `7.5 m` / `54.0 m` | **`6.40 s`** / **`28.1 s`** | **`70.2x`** / **`115.3x`** | 3-stream 2-GPU FP64 Subtract; batched `M=16` pruned-FFT LocalRes |
| **`Polish Apply`** (CPU / 2-GPU MPI) | EMPIAR-10204 Beta-Gal | `225.6 s` | **`15.4`** / **`13.7 s`** | **`14.61x`** / **`16.50x`** | 2-GPU FP64 beats matched CPU across all 5 hosts; `CC = 0.999994` |

*\*80S `InitialModel K=3` shows a bimodal bifurcation after iter ~85 in both Stock and Neon; branch-matched speedups are `5.40x-8.25x` on 80S and `9.1x-16.3x` on Beta-Gal (see [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)).*

### Cryo-ET / Subtomogram Averaging (STA)

| Job | Public Dataset | Stock 5.1.1 | RELION-5 Neon | Speedup | Gold-Standard Parity / Notes |
|---|---|---:|---:|---:|---|
| **`ReconstructTomogram --gpu`** (WBP, 5 split) | EMPIAR-10164 | `146.0 s` | **`7.16 s`** | **`20.39x`** | GPU WBP + 2D resampling + async I/O; `CC = 1.0000000` |
| **`Subtomo --stack2d --gpu`** (30.6k) / 3D CPU | EMPIAR-10164 | `27.4 m` / `15.1 s` | **`38.3 s`** / **`7.26 s`** | **`42.9x`** / **`2.09x`** | Mode B 3D CPU `2.09x` faster; `13.2x-64.9x` 2-GPU across 5 hosts |
| **`Class3D --skip_align`** (Mode A GPU) | EMPIAR-10164 (`192^3 K=6` / `128^3 K=4`) | `245.0 s` / `144.5 s` | **`30.1 s`** / **`24.2 s`** (2-GPU) | **`8.13x`** / **`5.96x`** | 1-GPU `6.91x`/`5.74x`; `minCC = 0.99990-0.99999` vs Stock; `=2` self-check PASS |
| **`Class3D --skip_align`** (CPU-Only Mode A) | EMPIAR-10164 (`6k K=6`) | `24.0 s` | **`11.0 s`** (AVX-512) | **`2.19x`** | AVX2 `11.2 s` (`2.14x`); Mode B 3D `1.30x`; `CC = 1.000000000000` |
| **`Refine3D` Mode A** (bin-1 `192px` / bin-6 `30.6k`) | EMPIAR-10164 | `265 s` / `28.5 m` | **`27.3 s`** / **`5.7 m`** | **`9.72x`** / **`5.01x`** | GPU FP64 `tomo_sum_ctf2` & fused Mode A coarse diff2 |
| **`ReconstructParticle --gpu`** (`b=512 C6`) | EMPIAR-10164 (`job025`/`job078`) | `439.7` / `433.3 s` | **`38.8`** / **`38.5 s`** | **`11.34x`** / **`11.27x`** | Exact Stock PP `3.98769 A` / `3.32308 A`; `CC = 1.0000` |
| **`CtfRefine --gpu`** (`b=512`, full) | EMPIAR-10164 | `13.3 m` | **`31.5 s`** | **`25.35x`** | VRAM slice cache + reduced-reg FP64 kernels; exact `3.86866 A` |
| **`Align / Polish --gpu`** (`b=512`, 5 tomos) | EMPIAR-10164 | `157.7 m` | **`2.9 m`** (`173.4 s`) | **`54.56x`** | Ozaki Tensor-Core FP64 GEMM; `367,518` shift rows verified |
| **`LocalRes --gpu`** (`192px`) | EMPIAR-10164 | `304.1 s` | **`2.51 s`** | **`121.2x`** | `CC = 1.0000000`, `max_abs_diff = 0.0` |

## What Changes for Users (Start Here)

- **Single-Particle Analysis -> [`docs/SPA_USER_GUIDE.md`](docs/SPA_USER_GUIDE.md)**: Default-ON dynamic VRAM pool, batched 2D/3D GPU and 3-tier SIMD CPU engines, multi-core CPU polishing, `/dev/shm` Blush & Topaz daemons; opt-in `--gpu` on 10 SPA utilities (`MotionCorr --use_own`, `Extract`, `CtfRefine`, `Polish`, `Subtract`, `Reconstruct`, `ExternalReconstruct`, `MaskCreate`, `PostProcess`, `LocalRes`), opt-in algorithmic extensions (`--per_particle_scale`, `--dynamic_automask`, `--focused_mask`, `--reg_defocus_sigma`), and isolated out-of-process Warp/WarpTools (`relion_warp`).
- **Helical Reconstruction -> [`docs/HELICAL_USER_GUIDE.md`](docs/HELICAL_USER_GUIDE.md)**: Default-ON unlocked helical `Class2D` EM/VDAM, `Class3D`, `Refine3D --helical_symmetry_search`, 3D helical VDAM GPU M-step, lock-free `helix_inimodel2d`, and 5 upstream helical fixes (`RELION_HELIX_STOCK_BUG_COMPAT=0|1`); opt-in `--gpu`/`--j` for `--helix` extraction, `--LoG --gpu` picking, and single-upload GPU `relion_helix_toolbox`.
- **Cryo-ET / STA -> [`docs/STA_USER_GUIDE.md`](docs/STA_USER_GUIDE.md)**: Default-ON Mode A & B `relion_refine` GPU & CPU engines (including native Mode A GPU `Class3D --skip_align` and zero-idle-context CPU fallback), LPT+SHM MPI work-stealing, multi-GPU CryoCARE prediction, and 6 upstream cryo-ET math fixes; opt-in `--gpu` across all 5 Jaz STA binaries plus shared utilities in `relion --tomo`.
- **Slow Storage (NFS / NAS) & SLURM -> [`docs/STORAGE_AND_SLURM_CACHE.md`](docs/STORAGE_AND_SLURM_CACHE.md)**: Source-mirrored persistent local NVMe cache (`RELION_LOCAL_CACHE_DIR`, survives `Select`/subset splits with MPI lazy copy-on-first-pass), async 3D checkpoints, 1-movie prefetch, local stage-out, and SLURM prolog/epilog hygiene.

> **Verification & Stock 5.1.1 Interop:** All **`45/45` (`22/22` SPA + `23/23` Tomo-mode)** active GUI default `job.star` files open with `0` warnings in untouched Stock RELION 5.1.1; **`18/18`** CTest suites (`145` Catch2 cases [`131` CPU + `14` GPU], `14` CLI regressions; `14` suites on `-DCUDA=OFF` / CI) and **`83/83`** Python unit tests PASS; **`72/72`** `compute-sanitizer` runs (`memcheck`, `racecheck`, `synccheck`, `initcheck`) with `0` errors on `sm_86` + `sm_75`; Host `ASan+UBSan` (`14/14` CTest, `0` errors), `-DDoublePrec_ACC=ON` (`18/18`), `-DBUILD_PPS_EXP=ON` (`18/18`), `Clang 23.1.7` (`131/131` CPU Catch2, `18.9M` assertions), physical 2-host multi-node MPI (`6/6`, `CC=1.0`), and live `Xvfb` GUI audit (`45/45` tabs + `159` non-default Neon option round-trips + `4,354` CLI flags `0` misspelled) all PASS with `0` GPU OOMs.

## Documentation Map & Branches

- **User Guides**: [SPA User Guide](docs/SPA_USER_GUIDE.md) | [Helical User Guide](docs/HELICAL_USER_GUIDE.md) | [Cryo-ET / STA User Guide](docs/STA_USER_GUIDE.md) | [Opt-In Algorithmic Extensions](docs/OPT_IN_ALGORITHMS.md)
- **Install, Storage & Tuning**: [Build & Install Guide](docs/BUILD_AND_INSTALL.md) | [NFS / SLURM Cache Guide](docs/STORAGE_AND_SLURM_CACHE.md) | [Performance Tuning & HPC](docs/PERFORMANCE_TUNING.md)
- **Engineering & Provenance**: [Benchmarks & Gold-Standard Verification](docs/BENCHMARKS.md) | [Technical Overview & `RELION_*` Reference](docs/TECHNICAL_OVERVIEW.md) | [Issues, Audit Fixes & Roadmap](docs/ISSUES_AND_BOTTLENECKS.md) | [Attribution & Licensing](ATTRIBUTION.md) | [Changelog](CHANGELOG.md) | [Contributing](CONTRIBUTING.md)
- **Branches**: `main` (validated release) | `dev` (active integration) | `upstream-ver5.1` (untouched `3dem/relion` `e7823d26` baseline for `git diff origin/upstream-ver5.1..main -- src/`).

## Maintainer, Attribution, Citations & Licensing

Maintained by **Ole Unseld** (`ole.unseld@ki.se`, LabBMH) and developed/audited using **Google Antigravity (`agy`) / Gemini Neon**. Built on [`3dem/relion`](https://github.com/3dem/relion) (`ver5.1`, **GPL-2.0-or-later**, [`LICENSE`](LICENSE) / [`COPYING`](COPYING), [`AUTHORS`](AUTHORS)) with major optimizations adapted from [`genisvalentin/relion`](https://github.com/genisvalentin/relion) (`relion-opt-v16`, `feature/cpu-polishing` & PR #2, GPL-2.0-or-later) and [`moritztng/tt-cryo`](https://github.com/moritztng/tt-cryo) (GPL-2.0-or-later). Companion recipes under `neon_tools/` run strictly out-of-process and retain their verbatim upstream licenses ([`neon_tools/README.md`](neon_tools/README.md)). Please cite upstream **RELION** and every original tool or method used in your workflow ([`ATTRIBUTION.md`](ATTRIBUTION.md), [`CITATION.cff`](CITATION.cff)).

<details>
<summary><b>Click to expand: Full Tool, Method, Dataset Citations & Prior-Art Notice</b></summary>

- **RELION Core & Methods** (`3dem/relion`): [Scheres (2012)](https://doi.org/10.1016/j.jsb.2012.09.006); [Chen et al. (2013)](https://doi.org/10.1016/j.ultramic.2013.06.004); [Bai et al. (2015)](https://doi.org/10.7554/eLife.11182); [Kimanius et al. (2016)](https://doi.org/10.7554/eLife.18722); [Zivanov et al. (2018)](https://doi.org/10.7554/eLife.42166); [Nakane et al. (2018)](https://doi.org/10.7554/eLife.36861); [Zivanov et al. (2019)](https://doi.org/10.1107/S205225251801463X); [Zivanov et al. (2020)](https://doi.org/10.1107/S2052252520000081); [Kimanius et al. (2021)](https://doi.org/10.1042/BCJ20210708); [Burt et al. (2024)](https://doi.org/10.1002/2211-5463.13873).
- **Companion Tools**: **Warp / WarpTools & BoxNet** ([Tegunov & Cramer, 2019](https://doi.org/10.1038/s41592-019-0580-y)); **Blush** ([Kimanius et al., 2024](https://doi.org/10.1038/s41592-024-02304-8)); **CTFFIND5/4** ([Elferich et al., 2024](https://doi.org/10.7554/eLife.97227); [Rohou & Grigorieff, 2015](https://doi.org/10.1016/j.jsb.2015.08.008)); **Topaz** ([Bepler et al., 2019](https://doi.org/10.1038/s41592-019-0575-8); [Lovestam & Scheres, 2022](https://doi.org/10.1039/d2fd00034b)); **UCSF pyem** ([Asarnow et al., 2019](https://doi.org/10.5281/zenodo.3576630)); **SIDESPLITTER** ([Ramlaul et al., 2020](https://doi.org/10.1016/j.jsb.2020.107545)); **spIsoNet** ([Liu et al., 2025](https://doi.org/10.1038/s41592-024-02505-1)); **RECOVAR** ([Gilles & Singer, 2025](https://doi.org/10.1073/pnas.2419140122)); **3DFSC / Sphericity / SCF\* / Orientation Diagnostics** ([Wadell, 1935](https://doi.org/10.1086/624298); [Tan et al., 2017](https://doi.org/10.1038/nmeth.4347); [Baldwin & Lyumkis, 2020](https://doi.org/10.1016/j.pbiomolbio.2019.09.002), [2021](https://doi.org/10.1016/j.pbiomolbio.2020.06.003); [Peretroukhin et al., 2026](https://doi.org/10.64898/2026.08.11.744264)).
- **Upstream Open-Source Optimizations**: Genis Valentin & contributors ([`genisvalentin/relion`](https://github.com/genisvalentin/relion), `relion-opt-v16`, `feature/cpu-polishing` & PR #2); Moritz Thüning & contributors ([`moritztng/tt-cryo`](https://github.com/moritztng/tt-cryo)).
- **Public Benchmark Datasets**: **EMPIAR-10028** ([Wong et al., 2014](https://doi.org/10.7554/eLife.03080)), **EMPIAR-10204** ([Kato et al., EMD-6840](https://doi.org/10.6019/EMPIAR-10204)), **EMPIAR-10180** ([Plaschka et al., 2017](https://doi.org/10.1038/nature22799)), **EMPIAR-10164** ([Schur et al., 2016](https://doi.org/10.1126/science.aaf9620); Zenodo `10.5281/zenodo.11068319`), **EMPIAR-10045** ([Bharat & Scheres, 2016](https://doi.org/10.1038/nprot.2016.124)), **EMPIAR-10020** ([Fromm et al., 2015](https://doi.org/10.1016/j.jsb.2014.12.002)), **EMPIAR-10230** ([Fitzpatrick et al., 2017](https://doi.org/10.1038/nature23002)), and **EMPIAR-10019** ([Kudryashev et al., 2015](https://doi.org/10.1016/j.cell.2015.01.037)).
- **Prior Art & Trademarks**: Opt-in extensions (`--per_particle_scale`, `--dynamic_automask`, `--focused_mask`, `--reg_defocus_sigma`, `relion_neon_diag orient`) are independent clean-room GPL-2.0-or-later implementations for RELION's Bayesian framework drawing conceptual inspiration from the broader cryo-EM literature, including CryoSPARC ([Punjani et al., 2017](https://doi.org/10.1038/nmeth.4169), [2020](https://doi.org/10.1038/s41592-020-00990-8)) and Warp ([Tegunov & Cramer, 2019](https://doi.org/10.1038/s41592-019-0580-y)). See [`ATTRIBUTION.md`](ATTRIBUTION.md) for full details. *CryoSPARC* is a trademark of Structura Biotechnology Inc.; RELION-5 Neon is an independent open-source project and is not affiliated with, endorsed by, or sponsored by Structura Biotechnology Inc.

</details>
