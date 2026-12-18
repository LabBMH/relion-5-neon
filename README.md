# RELION-5 Neon

**RELION-5 Neon** is a strictly math-preserving, Gold-Standard-compliant, performance-optimized fork of **RELION 5.1.1** (`3dem/relion` `ver5.1` @ `e7823d26`) engineered for modern and legacy NVIDIA cryo-EM workstations (`sm_75` Turing, `sm_86` Ampere, `sm_89` Ada Lovelace, `sm_120` Blackwell).

> **Maintainer & Development Attribution:** Maintained by **Ole Unseld** (`ole.unseld@ki.se`, LabBMH) and implemented, optimized, audited, and verified using **Google Antigravity (`agy`) / Gemini Neon**. Built on upstream **[`3dem/relion`](https://github.com/3dem/relion)** (`ver5.1`, GPL-2.0) with major GPU/CPU optimizations and adaptations from **[`genisvalentin/relion`](https://github.com/genisvalentin/relion)** (`relion-opt-v16` and `feature/cpu-polishing`, GPL-2.0) and **[`moritztng/tt-cryo`](https://github.com/moritztng/tt-cryo)** (GPL-2.0).

![RELION-5 Neon Benchmark Summary](docs/benchmarks/fig1_headline_speedups.png)

---

## Key Changes (`v5.0.0`)

- **Dynamic GPU VRAM Allocation (Zero `--free_gpu_memory` Tuning)**: Replaces RELION's static pre-allocated GPU pool with a 0-byte 3-tier dynamic VRAM slab allocator and cross-process PCI-bus memory pressure coordination. Peak VRAM drops from `23.3 GiB` stock to `3.0-9.5 GiB` on 24 GiB GPUs (and from `9.7-10.8 GiB` to `2.4-6.4 GiB` on 11-12 GiB GPUs) across tested 2D, 3D, and InitialModel jobs, allowing `512^3` refinements and concurrent multi-job sharing without manual memory flags.
- **Single Unified Multi-Arch Binary (`sm_75` / `sm_86` / `sm_89` / `sm_120`)**: Automatically inspects each GPU's L2 cache size and live free VRAM at runtime to select the E-step kernel policy, avoiding small-L2 stalls on 11-12 GiB Turing/Ampere GPUs while utilizing 72 MiB L2 Ada/Blackwell GPUs.
- **Single-Particle Pipeline Acceleration (Measured vs Stock RELION 5.1.1)**:
  - **3D Auto-Refine & Class3D**: On EMPIAR-10028 80S Ribosome (`360^3`, 105,247 particles, 2x RTX 4090, full convergence to `3.22-3.26 A`): **8.17x** iso-I/O (`--preread_images`, 29 vs 31 iters) and **9.68x** with NVMe streaming (`31` iters exact iso-iter, `134.5m -> 13.9m`) for Standard `Refine3D`; **14.64x** (`35` vs `36` iters, `329.3m -> 22.5m`, `3.1x` less host RAM) for `Refine3D + Blush`. Speedups are smaller on lower-L2/FP32-only GPUs (e.g., `2.50x` to `3.91x` across an 8-job 3D suite on 11-12 GiB Turing/Ampere cards).
  - **2D Classification (`Class2D` VDAM & EM)**: **9.12x** on `Class2D VDAM` (`K=100`, 200 iters, `25.0m -> 2.7m`), **3.66x** on `Class2D EM` (first 3 full 105k iters), and **5.95x** on converged 25-iter `Class2D EM` (10k subset, `7.20 A`) via multi-class batched 2D GEMM, sparse coarse-to-fine candidates, tiled 2D backprojection, and a GPU-resident FP64 VDAM M-step.
  - **De Novo `InitialModel` (3D VDAM)**: **10.22x** (`K=3`, 200 iters, 105k particles, `79.2m -> 7.7m`, 3D M-step `28.8x` faster) via resilient 3D gradient batching, gradient-enabled `BP8`, and multi-GPU peer-to-peer projector updates.
  - **Bayesian Polishing (Default CPU + Opt-In GPU)**: **15.0x** on a 24-core CPU (`229.9s -> 15.3s`, 24 native `uint16` DEFLATE movies, bit-exact `0.0` determinism, CC `0.999994`) and **12.1x** with opt-in 2-GPU MPI `--gpu`. On high-core-count CPUs, the default CPU path is faster than `--gpu`; `--gpu` is primarily useful on low-core-count CPUs (4-8 cores) or shared hosts.
  - **SPA Preprocessing & Utilities**: Opt-in GPU acceleration for `MotionCorr`, `Extract`, `Subtract`, `Reconstruct`, `CtfRefine`, `LocalRes`, `MaskCreate`, `PostProcess`, plus persistent `/dev/shm` `Blush` and `Topaz` daemons and native `CTFFIND 5.0.2` integration.
- **Strictly Math-Preserving & Runtime Self-Checkable**: All performance optimizations preserve Gold-Standard half-set isolation (`0 / 105,247` subset mismatches, Half-2 corruption canary Half-1 pose diff `0.0000`, official Stock 5.1.1 PostProcess `3.25946 A`, masked map CC `0.9975-0.999998`). Every major optimization exposes a `RELION_*=0|1|2` environment toggle (`0` = disable, `1` = enable, `2` = live numerical self-check against the reference path).
- **Strictly Opt-In Algorithmic Extensions (OFF by Default)**: Includes per-particle intensity scaling (`--per_particle_scale`), Huber-IRLS spatially regularized per-particle defocus (`--reg_defocus_sigma`), conservative dynamic auto-masking (`--dynamic_automask`), COM-pivoted RAM-subtracted focused refinement (`--focused_mask`, 0 GB disk bloat), Class3D early stopping, and out-of-process ecosystem tools (`Blush`, `SideSplitter GPU`, `spIsoNet`, `RECOVAR`, `Topaz`, `CTFFIND5`, `pyem`, `relion_neon_diag`). When omitted, behavior matches Stock RELION 5.1.1 algorithms.

---

## Summary of Benchmarks Across All Major SPA Jobs (vs Stock RELION 5.1.1)

> **Transparency & Scope Note:** These benchmarks cover a **limited set of datasets and a limited number of `-np`, `--j`, and `--pool` configurations** on two test workstations. Real-world speedups and optimal thread/MPI settings will vary with dataset size, box size, symmetry, GPU L2/VRAM tier, CPU core count, and storage backend (local NVMe vs shared NFS). See [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) for exact CLI flags, full-run vs fixed-iteration scope, iso-I/O vs streaming decompositions, CPU-only vs `--gpu` splits, and local NVMe vs NFS comparisons.

| Pipeline Stage | Scope | Dataset | Hardware | Stock 5.1.1 | Neon `v5.0.0` | Speedup | Peak VRAM / Parity Notes |
|---|---|---|---|---:|---:|---:|---|
| **`MotionCorr --use_own`** | Full (24 movies) | EMPIAR-10061 Beta-Gal | RTX 4090 / 3080 Ti (`--gpu`) | `117.2` / `279.3 s` | **`15.1` / `25.2 s`** | **`7.79x` / `11.07x`** | `2.6 GiB`; `7.61x` on K3 `bin=1` |
| **`CTFFIND 5.0.2` (batch)** | Full (24 mics) | EMPIAR-10061 Beta-Gal | 24C / 14C CPU | `3.53` / `4.84 s` | **`0.62` / `1.19 s`** | **`5.69x` / `4.07x`** | `7.7x-17.3x` on K3 PS/tilt+thickness |
| **`AutoPick` (LoG / Template)** | Full (12 K3 mics) | K3 micrographs | 24C CPU / RTX 4090 | baseline | - | **`3.53x` / `1.50x`** | `100.000%` bit-exact (`0.0000 px`) |
| **`AutoPick` Topaz daemon** | Full (12 K3 mics) | K3 micrographs | RTX 4090 | `35.0 s` | **`4.5 s`** | **`7.73x`** (`7.87x` NFS) | `75,031/75,031` bit-exact; `5-8x` less VRAM |
| **`Extract` (`preprocess`)** | Full (128 K3 mics) | 4,282 K3 particles | 24C CPU / RTX 4090 (`--gpu`) | baseline | - | **`5.00x`** CPU / **`8.42x`** GPU | `5.26x` CPU on NFS; bit-exact dust removal |
| **`Class2D VDAM` (`K=100`)** | Full (`200` iters) | EMPIAR-10028 80S (105k) | 2x RTX 4090 | `25.0 min` | **`2.7 min`** | **`9.12x`** | `23.3 -> 3.9 GiB`; `8.75x`/`8.27x` on 12G/11G |
| **`Class2D EM` (`K=50` / `100`)** | `25` it (10k) / `3` it (105k) | EMPIAR-10028 80S | 2x RTX 4090 | `8.2` / `27.6 min` | **`1.4` / `7.5 min`** | **`5.95x` / `3.66x`** | `23.3 -> 2.7-3.0 GiB`; Stack CC `0.999999` |
| **`InitialModel K=3`** | Full (`200` iters) | EMPIAR-10028 80S (105k) | 2x RTX 4090 | `79.2 min` | **`7.7 min`** | **`10.22x`** | `23.3 -> 8.0 GiB`; `9.31x`/`7.44x` on 12G/11G |
| **`Refine3D` Std (`--preread`)** | Full (`29` vs `31` it, `3.26 A`) | EMPIAR-10028 80S (105k) | 2x RTX 4090 (iso-I/O) | `134.5 min` | **`16.5 min`** | **`8.17x`** | `23.3 -> 9.5 GiB`, exact Stock PostProcess |
| **`Refine3D` Std (stream)** | Full (`31` vs `31` it, `3.24 A`) | EMPIAR-10028 80S (105k) | 2x RTX 4090 (NVMe) | `134.5 min` | **`13.9 min`** | **`9.68x`** | `23.3 -> 9.5 GiB`, `79 GiB` Host RAM |
| **`Refine3D` + Blush (stream)** | Full (`35` vs `36` it, `3.22 A`) | EMPIAR-10028 80S (105k) | 2x RTX 4090 (NVMe) | `329.3 min` | **`22.5 min`** | **`14.64x`** | `256 -> 84 GiB` Host RAM (`3.1x` less) |
| **`Class3D` Align (Std / Blush)** | Fixed (`5` iters) | EMPIAR-10028 80S (105k) | 2x RTX 4090 (stream) | `447` / `654 s` | **`92` / `121 s`** | **`4.85x` / `5.41x`** | `2.1` / `5.8 GiB` (`3.17x`/`3.74x` preread) |
| **`Class3D --skip_align`** | Fixed (`5` iters) | 80S (105k) / Beta-Gal | 2x 4090 / 1x 3080 Ti | `424` / `576 s` (+Blush) | **`111` / `53 s`** | **`3.83x` / `10.80x`** | `2.87x` / `7.28x` without Blush |
| **`CtfRefine`** | Full (105,247 pts) | EMPIAR-10028 80S | 8T CPU / RTX 4090 (`--gpu`) | `939.7 s` | **`311.0`** / **`163.9 s`** | **`3.02x`** CPU / **`5.73x`** GPU | `6.9 GiB` VRAM; `4.97x-5.14x` on Beta-Gal |
| **`Polish Training` (`--params3`)** | Full (`--min_p 3000`) | EMPIAR-10061 Beta-Gal | 24C/48T CPU | `979.1 s` | **`134.8 s`** | **`7.26x`** | Exact `0.45 1290 2.655` |
| **`Polish Apply`** | Full (24 movies, 4,760 pts) | EMPIAR-10061 Beta-Gal | 24C CPU / 2x 4090 MPI | `229.9 s` | **`15.3`** / **`19.0 s`** | **`15.00x`** CPU / **`12.11x`** GPU | `10.2 GiB` RSS, CC `0.999994` (`0.0` diff) |
| **`Particle Subtract`** | Full (105,247 pts) | EMPIAR-10028 80S | 8T CPU / RTX 4090 (`--gpu`) | `449.0 s` | **`102.8`** / **`13.0 s`** | **`4.37x`** CPU / **`34.54x`** GPU | `3.9 GiB` VRAM |
| **`Reconstruct 3D`** | Full (105,247 pts) | EMPIAR-10028 80S | 8T CPU / RTX 4090 (`--gpu`) | `744.7 s` | **`202.2`** / **`22.3 s`** | **`3.68x`** CPU / **`33.38x`** GPU | Exact FP64 GPU M-step (`5.3 GiB`) |
| **`MaskCreate`** | Full (`360^3` / `256^3`) | 80S / Beta-Gal | 6T CPU / RTX 4090 (`--gpu`) | `32.5` / `18.4 s` | **`0.47 s`** GPU / **`0.44 s`** CPU | **`69.04x`** GPU / **`41.77x`** CPU | `1.5 GiB` VRAM on `360^3` |
| **`PostProcess`** | Full (`360^3` / `256^3`) | 80S / Beta-Gal | 6T CPU / RTX 4090 (`--gpu`) | `9.72` / `6.08 s` | **`2.10`** / **`0.96 s`** | **`4.63x`** / **`6.33x`** GPU | `3.86x` CPU on Beta-Gal |
| **`LocalRes`** | Full (`360^3` / `256^3`) | 80S / Beta-Gal | 8T CPU / RTX 4090 (`--gpu`) | `54.0 m` / `594 s` | **`2.4 m`** CPU / **`50 s`** GPU | **`22.64x`** CPU / **`65.40x`** GPU | `84.05x` GPU on Beta-Gal (`7.1 s`) |

See [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) for all 6 unified benchmark figures, full 15-stage pipeline speedups, cross-architecture tables, parameter sweeps, Gold-Standard verification, and side-by-side 2D class contact sheets.

---

## New Opt-In Features & Companion Tools

All algorithmic features below are **strictly opt-in (OFF by default)** so that omitting these flags runs Stock RELION 5.1.1 algorithms identically. All native features and opt-in GPU accelerations are exposed directly in the FLTK GUI (`Neon` job tabs and top-bar tools menu) with zero manual CLI flags required. See [`docs/OPT_IN_ALGORITHMS.md`](docs/OPT_IN_ALGORITHMS.md) for mathematical formulations, flags, and validation.

### Native Opt-In Algorithmic Extensions (`relion_refine`, `relion_ctf_refine`)
- **Per-Particle Intensity Scaling (`--per_particle_scale`)**: Gold-Standard-pure Empirical-Bayes MAP per-particle contrast scaling stored in `_rlnCtfScalefactor`, with Lagged-EM (default), experimental Deep Joint profiled E-step (`relion_refine_pps_exp`), and Class3D Frozen Consensus Scale (`--per_particle_scale_consensus_init`) modes.
- **Spatially Regularized Per-Particle Defocus (`--reg_defocus_sigma` / `--reg_defocus_plane`)**: Robust Huber-IRLS 2D tilted ice-plane fitting per micrograph in `relion_ctf_refine`, with optional CTFFIND-5 sample tilt and ice-thickness priors (`--reg_defocus_use_tilt_prior`).
- **Conservative Dynamic Auto-Masking (`--dynamic_automask`)**: On-the-fly solvent mask generation in physical Angstroms once half-map resolution crosses `--dynamic_automask_min_res`, with optional outer envelope constraint (`--dynamic_automask_envelope`) and automatic phase-randomized solvent-corrected FSC.
- **True Focused Local Refinement & Classification (`--focused_mask`)**: Automatic center-of-mass (COM) pivoting combined with Gold-Standard-pure on-the-fly half-map signal subtraction in RAM (**0 GB subtracted `.mrcs` disk bloat**) and automatic `--solvent_correct_fsc`.
- **Class3D Early Stopping (`--class3d_early_stop_*`)**: Automatically terminates `Class3D` once class switching stays below a user threshold for a configurable patience window.
- **FLTK GUI Upgrades**: Dark/HiDPI-scalable theme (`RELION_GUI_SCALE`), dedicated `Neon` job tabs for opt-in GPU and algorithmic controls, and a unified `relion_neon_gui_tool` dispatcher.

### Out-of-Process Companion Integrations (`neon_tools/`)
- **Persistent `/dev/shm` Blush Daemon (`neon_tools/blush/`)**: Eliminates per-iteration Python/PyTorch cold starts and network-storage temp half-map writes (lossless FP32 default, MIT).
- **Native CTFFIND 5.0.2 Integration (`neon_tools/ctffind5/`)**: Headless static-wxBase + FFTW3F build with persistent `--batch-stdin` worker pool, tilt/thickness metadata parsing, and full CTFFIND 4.1 compatibility (Janelia 1.2 / GPL-2.0-or-later).
- **Topaz v0.3.21 Daemon (`neon_tools/topaz/`)**: Persistent AF_UNIX `/dev/shm` daemon with `5-8x` lower VRAM (`torch.inference_mode()`), LMB `--filaments` support, and multi-GPU sharding (GPL-3.0).
- **Accelerated `pyem v0.69` (`neon_tools/pyem/`)**: Fast `relion_csparc2star` with lazy imports, Numba Euler conversion, buffered STAR I/O, and CryoSPARC v4.5-5.1 compatibility fixes (GPL-3.0).
- **SideSplitter v1.2 GPU (`neon_tools/sidesplitter/`)**: Local-SNR half-map regularization (zero neural network weights) with OpenMP + opt-in CUDA cuFFT GPU backend and `/dev/shm` IPC (GPL-3.0).
- **spIsoNet Fixed-AMP Daemon (`neon_tools/spisonet/`)**: Self-supervised anisotropy restoration with fixed mixed precision, persistent `/dev/shm` daemon, and post-hoc `PostProcess` integration (MIT).
- **Isolated RECOVAR (`neon_tools/recovar/`)**: Continuous conformational heterogeneity inside an isolated Python 3.11 / JAX CUDA 12 conda environment with VRAM guardrails (MIT).
- **Neon Diagnostics & Curation CLI (`relion_neon_diag`, `neon_tools/neon_diag/`)**: Clean-room vectorized 3DFSC, Sphericity, cFAR, tFAR, $SCF^*$, quality-aware angular rebalancing (`orient --rebalance`), Class3D convergence audit (`class3d`), and per-particle scale audit (`scale`) (GPL-2.0-or-later).

---

## Quick Build & Verification

```bash
git clone https://github.com/LabBMH/relion-5-neon.git
cd relion-5-neon
mkdir build && cd build

# Unified multi-architecture CUDA build (adjust CUDA_ARCH for your GPUs)
cmake .. \
  -DCUDA=ON \
  -DCUDA_ARCH="75;86;89" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_FLAGS_RELEASE="-O3 -march=native" \
  -DCMAKE_CXX_FLAGS_RELEASE="-O3 -march=native" \
  -DBUILD_TESTS=ON

make -j$(nproc)

# Run Catch2 unit test suite (109 assertions in 6 test cases)
./bin/tests "[polish][cpu]"

# Optional: run per-node GPU/MPI/Blush smoke test
../neon_tools/verify_relion_neon.sh
```

See [`docs/BUILD_AND_INSTALL.md`](docs/BUILD_AND_INSTALL.md) for full dependency requirements, Blackwell (`sm_120`) flags, and companion `neon_tools/` setup recipes.

---

## Repository Branches

| Branch | Purpose |
|---|---|
| **`main`** | Default branch: latest fully validated runnable codebase (`v5.0.0`), documentation, and benchmark suite. |
| **`dev`** | Active development integration branch for new features and pull requests. |
| **`upstream-ver5.1`** | Untouched upstream `3dem/relion` `ver5.1` (`e7823d26`) reference baseline (`git diff upstream-ver5.1..main -- src/`). |

---

## Documentation Map

- [**Build & Installation Guide**](docs/BUILD_AND_INSTALL.md): Dependencies, multi-arch CUDA compilation, `neon_tools/` companion build recipes, and smoke tests.
- [**Technical Overview**](docs/TECHNICAL_OVERVIEW.md): Complete subsystem-by-subsystem breakdown of every optimization over Stock RELION 5.1.1, plus the `RELION_*=0|1|2` runtime toggle and self-check reference.
- [**Opt-In Algorithmic Extensions**](docs/OPT_IN_ALGORITHMS.md): Mathematical formulation, CLI flags, GUI controls, and empirical validation for per-particle intensity scaling, spatially regularized defocus, dynamic auto-masking, focused RAM-subtracted refinement, Class3D early stopping, and ecosystem companion tools.
- [**Benchmarks & Gold-Standard Verification**](docs/BENCHMARKS.md): Full single-GPU, multi-GPU, cross-architecture, large-box, full-pipeline, parameter-sweep, and visual 2D class cross-validation results.
- [**Performance Tuning & HPC Guide**](docs/PERFORMANCE_TUNING.md): Recommended `--j`, `--pool`, `--scratch_dir`, multi-GPU MPI vs single-process VDAM threading, and SLURM cgroup/affinity best practices.
- [**Attribution, Provenance & Licensing**](ATTRIBUTION.md): Full upstream provenance, GPL-2.0 license isolation, third-party tool licenses, and verified scientific citations.
- [**Changelog**](CHANGELOG.md) & [**Contributing**](CONTRIBUTING.md).

---

## Citations & Licensing

RELION-5 Neon core executables are distributed under the **GNU General Public License v2.0 or later (`GPL-2.0-or-later`)** ([`LICENSE`](LICENSE) / [`COPYING`](COPYING)), matching upstream `3dem/relion` source headers and preserving all upstream author credits ([`AUTHORS`](AUTHORS)). Out-of-process companion tool recipes under `neon_tools/` retain their respective verbatim upstream licenses (MIT, GPL-3.0, Janelia 1.2; see [`neon_tools/README.md`](neon_tools/README.md)).

Without the foundational work of the upstream **RELION** developers, companion-tool authors, and open-source optimization contributors listed below, none of this would be possible. If you use **RELION-5 Neon** in your research, please cite the original developers of upstream **RELION** and every initial tool or method you use in your workflow (full bibliographic entries and DOIs are listed in [`ATTRIBUTION.md`](ATTRIBUTION.md) and [`CITATION.cff`](CITATION.cff)):

- **RELION Core & Methods** (`3dem/relion`): Scheres (2012, *J. Struct. Biol.*); Kimanius et al. (2016, *eLife*; 2021, *Biochem. J.*); Zivanov et al. (2018, *eLife*; 2019, *IUCrJ* [Bayesian Polishing]; 2020, *IUCrJ* [CTF Refinement]); Nakane et al. (2018, *eLife* [Multi-Body]); Burt et al. (2024, *FEBS Open Bio*).
- **Blush Regularisation** (`3dem/relion-blush`): Kimanius et al. (2024, *Nature Methods*, https://doi.org/10.1038/s41592-024-02304-8).
- **CTFFIND5** (`timothygrant80/cisTEM`): Elferich et al. (2024, *eLife*, https://doi.org/10.7554/eLife.97227).
- **Topaz** (`tbepler/topaz`): Bepler et al. (2019, *Nature Methods*, https://doi.org/10.1038/s41592-019-0575-8).
- **UCSF pyem** (`asarnow/pyem`): Asarnow, Palovcak & Cheng (2019, *Zenodo*, https://doi.org/10.5281/zenodo.3576630).
- **SIDESPLITTER** (`StructuralBiology-ICLMedicine/SideSplitter`): Ramlaul et al. (2020, *J. Struct. Biol.*, https://doi.org/10.1016/j.jsb.2020.107545).
- **spIsoNet** (`IsoNet-cryoET/spIsoNet`): Liu et al. (2025, *Nature Methods*, https://doi.org/10.1038/s41592-024-02505-1).
- **RECOVAR** (`ma-gilles/recovar`): Gilles & Singer (2025, *PNAS*, https://doi.org/10.1073/pnas.2419140122).
- **3DFSC & SCF\*** (metrics implemented in `relion_neon_diag`): Tan et al. (2017, *Nature Methods*, https://doi.org/10.1038/nmeth.4347); Baldwin & Lyumkis (2020, *Prog. Biophys. Mol. Biol.*, https://doi.org/10.1016/j.pbiomolbio.2019.09.002).
- **Upstream Open-Source Optimization Projects**: Genis Valentin & contributors ([`genisvalentin/relion`](https://github.com/genisvalentin/relion), `relion-opt-v16` & `feature/cpu-polishing`); Moritz Tang & contributors ([`moritztng/tt-cryo`](https://github.com/moritztng/tt-cryo)).
- **Public Benchmark Datasets**: **EMPIAR-10028** 80S Ribosome (Wong et al., 2014, *eLife*, https://doi.org/10.7554/eLife.03080) and **EMPIAR-10061** Beta-Galactosidase (Bartesaghi et al., 2015, *Science*, https://doi.org/10.1126/science.aab1576).
