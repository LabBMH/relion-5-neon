# RELION-5 Neon

**RELION-5 Neon** is a strictly math-preserving, Gold-Standard-compliant, performance-optimized fork of **RELION 5.1.1** (`3dem/relion` `ver5.1` @ `e7823d26`) engineered for **single-particle analysis (SPA)** on modern and legacy NVIDIA cryo-EM workstations (`sm_75` Turing, `sm_86` Ampere, `sm_89` Ada Lovelace, `sm_120` Blackwell). **Scope note:** All optimizations, benchmarks, and verification gates in this repository target **single-particle analysis (SPA)**; **cryo-electron tomography (STA/tomo)** and **helical reconstruction** workflows have **not** been tested or benchmarked and should be treated as unverified. In addition, the FLTK **GUI** was partially reworked (with dedicated `Neon` tabs and tools) but has **not** yet been extensively tested; the majority of validation and benchmarking has been performed via the **CLI**, and comprehensive GUI testing is on the to-do list.

> **Maintainer & Development Attribution:** Maintained by **Ole Unseld** (`ole.unseld@ki.se`, LabBMH) and implemented, optimized, audited, and verified using **Google Antigravity (`agy`) / Gemini Neon**. Built on upstream **[`3dem/relion`](https://github.com/3dem/relion)** (`ver5.1`, GPL-2.0) with major GPU/CPU optimizations and adaptations from **[`genisvalentin/relion`](https://github.com/genisvalentin/relion)** (`relion-opt-v16` and `feature/cpu-polishing`, GPL-2.0) and **[`moritztng/tt-cryo`](https://github.com/moritztng/tt-cryo)** (GPL-2.0).

![RELION-5 Neon Benchmark Summary](docs/benchmarks/fig1_headline_speedups.png)

---

## What Is Different from Stock RELION 5.1.1?

RELION-5 Neon is designed as a drop-in replacement for Stock RELION 5.1.1 with four main differences:

1. **Dynamic GPU Memory & Unified Multi-Arch Binary (No `--free_gpu_memory` Tuning)**
   - Replaces Stock RELION's static GPU pre-allocation with a 0-byte 3-tier dynamic VRAM slab pool and cross-process GPU memory coordination, avoiding OOMs on 11-24 GiB GPUs, enabling concurrent multi-job GPU sharing, and fitting `512^3` refinements without manual memory flags.
   - Compiles into a single binary across Turing (`sm_75`), Ampere (`sm_86`), Ada (`sm_89`), and Blackwell (`sm_120`) GPUs and adapts kernel dispatch at runtime to each GPU's L2 cache size and live free VRAM.
2. **Full-Pipeline GPU & CPU Acceleration (Math-Preserving, Default ON)**
   - Accelerates `Refine3D`, `Class3D`, `MultiBody`, `Class2D` (VDAM & EM), `InitialModel` (3D VDAM), and Bayesian Polishing (hardened multi-core CPU engine by default plus opt-in `--gpu`), alongside opt-in `--gpu` utilities (`MotionCorr`, `Extract`, `Subtract`, `Reconstruct`, `CtfRefine`, `MaskCreate`, `PostProcess`, `LocalRes`).
   - Reduces load on shared network file servers (NFS) and host RAM via local NVMe streaming (`--scratch_dir`), persistent `/dev/shm` Blush and Topaz daemons, buffered sequential I/O, and direct reading of native compressed `uint16` TIFF movies.
3. **Strict Gold-Standard Parity, Built-In Self-Checks & Full Compatibility**
   - Preserves Stock RELION 5.1.1 Gold-Standard half-set isolation (`0 / 105,247` subset mismatches, Half-2 corruption canary Half-1 pose diff `0.0000`, official Stock 5.1.1 PostProcess `3.25946 A`, masked map CC `0.9975-0.999998`), EM/VDAM math, Friedel symmetry, handedness, and CTF conventions.
   - Every major optimization exposes a `RELION_*=0|1|2` runtime toggle (`0` = disable, `1` = enable, `2` = live side-by-side self-check against the reference path).
   - Fully compatible in both directions with Stock RELION 5 projects, STAR files, half-maps, and masks.
4. **Strictly Opt-In Algorithmic Extensions & Companion Tools (OFF by Default)**
   - Additional modern SPA methods and out-of-process ecosystem tools are detailed in [New Opt-In Features & Companion Tools](#new-opt-in-features--companion-tools) below. When omitted, RELION-5 Neon runs Stock RELION 5.1.1 algorithms identically.

---

## Benchmarks & Validation vs Stock RELION 5.1.1 (All Major SPA Jobs)

> **Transparency, Scope & Open Data Note:** All benchmarks below use **100% public EMPIAR datasets** (**EMPIAR-10028** 80S Ribosome `360^3`/`448^3`/`512^3`, **EMPIAR-10204** Beta-Galactosidase, and **EMPIAR-10180** Spliceosome) validated across **5 workstations, 10 GPUs, 6 GPU tiers, and all 4 NVIDIA architectures (`sm_75` Turing, `sm_86` Ampere, `sm_89` Ada, `sm_120` Blackwell)** (`1,259 / 1,267` public runs, `70 / 70` edge cases, `0` Neon GPU OOMs, Blush at stock-identical `FP32`). Real-world speedups vary with dataset size, box size, GPU L2/VRAM tier, CPU core count, and storage backend (local NVMe vs shared NFS). All final output maps, 2D class averages, contact sheets, and verification summaries are archived openly on **Zenodo** ([`10.5281/zenodo.25421025`](https://doi.org/10.5281/zenodo.25421025)). See [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) for all 8 unified benchmark figures and full 6-GPU tables, and [`docs/ISSUES_AND_BOTTLENECKS.md`](docs/ISSUES_AND_BOTTLENECKS.md) for bugs caught & fixed plus measured `v5.1+` bottlenecks.

| Pipeline Stage | Scope | Public Dataset | Hardware | Stock 5.1.1 | Neon `v5.0.0` | Speedup | Peak VRAM / Parity Notes |
|---|---|---|---|---:|---:|---:|---|
| **`MotionCorr --use_own`** | Full (24 movies) | EMPIAR-10204 Beta-Gal | RTX 4090 (`--gpu`) | `93.9 s` | **`14.3 s`** | **`6.55x`** | `5.89x` Blackwell, `8.20x` 3080 Ti |
| **`CTFFIND 5.0.2` (batch)** | Full (24 mics, `1T -> 12T`) | EMPIAR-10204 Beta-Gal | 24C CPU | `7.70 s` | **`0.59 s`** | **`13.05x`** | `11.88x` 12C Zen 4, `9.16x` 14C Skylake-X |
| **`AutoPick` Topaz daemon** | Full (24 mics) | EMPIAR-10204 Beta-Gal | RTX 4090 | `73.4 s` | **`6.61 s`** | **`11.11x`** | `8.51x` Blackwell, `9.32x` 3080 Ti; bit-exact |
| **`AutoPick` LoG (`--j`)** | Full (24 mics, `1T -> 12T`) | EMPIAR-10204 Beta-Gal | 24C CPU | `17.0 s` | **`4.44 s`** | **`3.83x`** | `4.37x` 12C Zen 4, `5.55x` 14C Skylake-X |
| **`Extract --gpu`** | Full (4,760 pts) | EMPIAR-10204 Beta-Gal | RTX 4090 | `9.33 s` | **`2.24 s`** | **`4.17x`** | `4.39x` Blackwell, `4.79x` 3080 Ti |
| **`Class2D VDAM` (`K=100`)** | Full (`200` iters) | EMPIAR-10028 80S (105k) | 2x RTX 4090 | `25.0 min` | **`2.7 min`** | **`9.12x`** | `22.8 -> 3.8 GiB`; `3.75x-8.62x` across 6 GPUs |
| **`Class2D EM` (`K=50`)** | `25` it (10k) | EMPIAR-10028 80S | 2x RTX 4090 | `359.1 s` | **`61.7 s`** | **`5.82x`** | `22.0 -> 1.6 GiB`; Stack CC `0.999999` |
| **`InitialModel K=3`** | Full (`200` it, 1-GPU) | EMPIAR-10028 80S (105k) | RTX 4090 | `59.3 min` | **`6.1 min`** | **`9.65x`** | `9.93x` Blackwell, `8.25x` Ada, `6.02x` 3080 Ti |
| **`Refine3D` Std (stream)** | Full (`31` it, `3.24 A`) | EMPIAR-10028 80S (105k) | 2x RTX 4090 (NVMe) | `134.5 min` | **`13.9 min`** | **`9.68x`** | `22.0 -> 8.0 GiB`; `8.17x` iso-I/O preread |
| **`Refine3D` + Blush (FP32)** | Full (`35` it, `3.22 A`) | EMPIAR-10028 80S (105k) | 2x RTX 4090 (NVMe) | `329.3 min` | **`22.5 min`** | **`14.64x`** | `256 -> 84 GiB` Host RAM (`3.1x` less) |
| **`Refine3D` `512^3` + Blush** | Fixed (`3` it, 30k) | EMPIAR-10028 80S (`512^3`) | 2x 4090 / BlkW / Ada | `17.8` / `17.1` / `20.5 m` | **`2.1`** / **`2.8`** / **`4.6 m`** | **`8.66x`** / **`6.11x`** / **`4.49x`** | Fits `20-24 GiB`, `0` OOMs, `-64%` Host RAM |
| **`Class3D` Align + Blush** | Fixed (`5` it, 20k) | EMPIAR-10028 80S | 2x RTX 4090 | `560.1 s` | **`67.6 s`** | **`8.28x`** | `22.0 -> 8.5 GiB`; `9.81x` at `K=8` |
| **`Class3D --skip_align` + Blush** | Fixed (`10` it, `K=8`, `10k`) | EMPIAR-10028 80S | 2x RTX 4090 | `34.0 min` | **`2.9 min`** | **`11.80x`** | `13.27x` 3080 Ti, `7.16x` Blackwell, `5.17x` Ada |
| **`Multi-Body` / `flex_analyse`** | `5` it (2-body) / 4-body | 80S / EMPIAR-10180 | 2x 4090 / 24C CPU | `28.3 m` / `140.6 s` | **`6.6 m`** / **`63.2 s`** | **`4.29x`** / **`2.23x`** | `22.0 -> 2.3 GiB` VRAM |
| **`CtfRefine` Full Aberr** | Full (`10k` pts) | EMPIAR-10028 80S | RTX 4090 (`--gpu`) | `312.6 s` | **`49.7 s`** | **`6.29x`** | `5.19x-7.04x` across all 6 GPU tiers |
| **`Polish Training` (`--params3`)** | Full (`--min_p 3000`) | EMPIAR-10204 Beta-Gal | 24C CPU | `15.3 min` | **`2.3 min`** | **`6.74x`** | `6.78x` 12C Zen 4; exact `0.45 1290 2.655` |
| **`Polish Apply` (CPU `-j 24`)** | Full (24 mov, 4,760 pts, matched `-j`) | EMPIAR-10204 Beta-Gal | 24C CPU | `225.6 s` | **`15.4 s`** | **`14.61x`** | Mean CC `0.999994` across all 24 `.mrcs` |
| **`Particle Subtract --gpu`** | Full (105,247 pts, 8T CPU base) | EMPIAR-10028 80S | RTX 4090 (`--gpu`) | `7.5 min` | **`13.0 s`** | **`34.54x`** | `3.9 GiB` VRAM |
| **`Reconstruct 3D --gpu`** | Full (105,247 pts, 1T CPU base) | EMPIAR-10028 80S | RTX 4090 (`--gpu`) | `12.4 min` | **`22.3 s`** | **`33.38x`** | Exact FP64 GPU M-step (`5.3 GiB`) |
| **`SIDESPLITTER --gpu`** | `360^3` / `256^3` default pairs | 80S / Beta-Gal | RTX 4090 (`--gpu`) | `232.8` / `136.5 s` | **`6.08`** / **`2.23 s`** | **`38.30x`** / **`61.19x`** | Export `SIDESPLITTER_GPU=0:1` for pure CLI |
| **`MaskCreate --gpu`** | Full (`360^3`) | EMPIAR-10028 80S | RTX 4090 (`--gpu`) | `32.5 s` | **`0.47 s`** | **`69.04x`** | `1.5 GiB` VRAM |
| **`PostProcess --gpu`** | Full (`360^3` / `256^3`) | 80S / Beta-Gal | RTX 4090 (`--gpu`) | `9.72` / `6.08 s` | **`2.10`** / **`0.96 s`** | **`4.63x`** / **`6.33x`** | Exact Stock FSC parity |
| **`LocalRes --gpu`** | Full (`360^3` / `256^3`, 4-rank MPI base) | 80S / Beta-Gal | RTX 4090 (`--gpu`) | `54.0 m` / `594 s` | **`49.6`** / **`7.1 s`** | **`65.40x`** / **`84.05x`** | `0` OOMs across all 6 GPUs |

See [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) for all 8 unified public benchmark figures, 6-GPU / 4-generation scaling tables, cold-cache NVMe vs NFS measurements, parameter sweeps, Gold-Standard verification, and side-by-side 2D class contact sheets.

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
- **Persistent `/dev/shm` Blush Daemon (`neon_tools/blush/`)**: Eliminates per-iteration Python/PyTorch cold starts and network-storage temp half-map writes (FP32 default, MIT).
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
| **`main`** | Default branch: latest fully validated runnable codebase (`v5.0.1`), documentation, and benchmark suite. |
| **`dev`** | Active development integration branch for new features and pull requests. |
| **`upstream-ver5.1`** | Untouched upstream `3dem/relion` `ver5.1` (`e7823d26`) reference baseline (`git diff upstream-ver5.1..main -- src/`). |

---

## Documentation Map

- [**Build & Installation Guide**](docs/BUILD_AND_INSTALL.md): Dependencies, multi-arch CUDA compilation, `neon_tools/` companion build recipes, and smoke tests.
- [**Technical Overview**](docs/TECHNICAL_OVERVIEW.md): Complete subsystem-by-subsystem breakdown of every optimization over Stock RELION 5.1.1, plus the `RELION_*=0|1|2` runtime toggle and self-check reference.
- [**Opt-In Algorithmic Extensions**](docs/OPT_IN_ALGORITHMS.md): Mathematical formulation, CLI flags, GUI controls, and empirical validation for per-particle intensity scaling, spatially regularized defocus, dynamic auto-masking, focused RAM-subtracted refinement, Class3D early stopping, and ecosystem companion tools.
- [**Benchmarks & Gold-Standard Verification**](docs/BENCHMARKS.md): Full 5-workstation / 6-GPU / 4-generation public benchmark suite (`8` unified figures), large-box `448^3`/`512^3` scaling, cold-cache NVMe vs NFS, parameter sweeps, Gold-Standard verification, and visual 2D class cross-validation.
- [**Real-World Issues, Fixes & Future Bottlenecks**](docs/ISSUES_AND_BOTTLENECKS.md): Production bugs caught and fixed across 5 workstations, CLI/environment traps, and empirically measured bottlenecks targeted for `v5.1+`.
- [**Performance Tuning & HPC Guide**](docs/PERFORMANCE_TUNING.md): Recommended `--j`, `--pool`, `--scratch_dir`, multi-GPU MPI vs single-process VDAM threading, and SLURM cgroup/affinity best practices.
- [**Attribution, Provenance & Licensing**](ATTRIBUTION.md): Full upstream provenance, GPL-2.0 license isolation, third-party tool licenses, and verified scientific citations.
- [**Changelog**](CHANGELOG.md) & [**Contributing**](CONTRIBUTING.md).

---

## Citations & Licensing

RELION-5 Neon core executables are distributed under the **GNU General Public License v2.0 or later (`GPL-2.0-or-later`)** ([`LICENSE`](LICENSE) / [`COPYING`](COPYING)), matching upstream `3dem/relion` source headers and preserving all upstream author credits ([`AUTHORS`](AUTHORS)). Out-of-process companion tool recipes under `neon_tools/` retain their respective verbatim upstream licenses (MIT, GPL-3.0, Janelia 1.2; see [`neon_tools/README.md`](neon_tools/README.md)).

Without the foundational work of the upstream **RELION** developers, companion-tool authors, and open-source optimization contributors listed below, none of this would be possible. If you use **RELION-5 Neon** in your research, please cite the original developers of upstream **RELION** and every initial tool or method you use in your workflow (full bibliographic entries and DOIs are listed in [`ATTRIBUTION.md`](ATTRIBUTION.md) and [`CITATION.cff`](CITATION.cff)):

- **RELION Core & Methods** (`3dem/relion`): [Scheres (2012, *J. Struct. Biol.*)](https://doi.org/10.1016/j.jsb.2012.09.006); [Chen et al. (2013, *Ultramicroscopy*, phase-randomized masked FSC)](https://doi.org/10.1016/j.ultramic.2013.06.004); [Bai et al. (2015, *eLife*, focused subtraction)](https://doi.org/10.7554/eLife.11182); [Kimanius et al. (2016, *eLife*)](https://doi.org/10.7554/eLife.18722); [Zivanov et al. (2018, *eLife*)](https://doi.org/10.7554/eLife.42166); [Nakane et al. (2018, *eLife*, Multi-Body)](https://doi.org/10.7554/eLife.36861); [Zivanov et al. (2019, *IUCrJ*, Bayesian Polishing)](https://doi.org/10.1107/S205225251801463X); [Zivanov et al. (2020, *IUCrJ*, CTF Refinement)](https://doi.org/10.1107/S2052252520000081); [Kimanius et al. (2021, *Biochem. J.*)](https://doi.org/10.1042/BCJ20210708); [Burt et al. (2024, *FEBS Open Bio*)](https://doi.org/10.1002/2211-5463.13873).
- **Blush Regularisation** (`3dem/relion-blush`): [Kimanius et al. (2024, *Nature Methods*)](https://doi.org/10.1038/s41592-024-02304-8).
- **CTFFIND5 & CTFFIND4** (`timothygrant80/cisTEM`): [Elferich et al. (2024, *eLife*)](https://doi.org/10.7554/eLife.97227); [Rohou & Grigorieff (2015, *J. Struct. Biol.*)](https://doi.org/10.1016/j.jsb.2015.08.008).
- **Topaz** (`tbepler/topaz`): [Bepler et al. (2019, *Nature Methods*)](https://doi.org/10.1038/s41592-019-0575-8); helical `--filaments` extension: [Lovestam & Scheres (2022, *Faraday Discuss.*)](https://doi.org/10.1039/d2fd00034b).
- **UCSF pyem** (`asarnow/pyem`): [Asarnow, Palovcak & Cheng (2019, *Zenodo*)](https://doi.org/10.5281/zenodo.3576630).
- **SIDESPLITTER** (`StructuralBiology-ICLMedicine/SideSplitter`): [Ramlaul et al. (2020, *J. Struct. Biol.*)](https://doi.org/10.1016/j.jsb.2020.107545).
- **spIsoNet** (`IsoNet-cryoET/spIsoNet`): [Liu et al. (2025, *Nature Methods*)](https://doi.org/10.1038/s41592-024-02505-1).
- **RECOVAR** (`ma-gilles/recovar`): [Gilles & Singer (2025, *PNAS*)](https://doi.org/10.1073/pnas.2419140122).
- **3DFSC, Sphericity, SCF\* & Orientation Diagnostics** (metrics implemented in `relion_neon_diag`): [Wadell (1935, *J. Geol.*)](https://doi.org/10.1086/624298); [Tan et al. (2017, *Nature Methods*)](https://doi.org/10.1038/nmeth.4347); [Baldwin & Lyumkis (2020, *Prog. Biophys. Mol. Biol.*)](https://doi.org/10.1016/j.pbiomolbio.2019.09.002); [Baldwin & Lyumkis (2021, *Prog. Biophys. Mol. Biol.*)](https://doi.org/10.1016/j.pbiomolbio.2020.06.003); [Peretroukhin, McLean & Punjani (2026, *bioRxiv*)](https://doi.org/10.64898/2026.08.11.744264).
- **Upstream Open-Source Optimization Projects**: Genis Valentin & contributors ([`genisvalentin/relion`](https://github.com/genisvalentin/relion), `relion-opt-v16` & `feature/cpu-polishing`); Moritz Thüning & contributors ([`moritztng/tt-cryo`](https://github.com/moritztng/tt-cryo)).
- **Public Benchmark Datasets**: **EMPIAR-10028** 80S Ribosome ([Wong et al., 2014, *eLife*](https://doi.org/10.7554/eLife.03080)), **EMPIAR-10204** Beta-Galactosidase / RELION 5.0 Tutorial ([Kato, Terahara & Namba, EMD-6840](https://doi.org/10.6019/EMPIAR-10204)), and **EMPIAR-10180** Pre-Catalytic Spliceosome ([Plaschka, Lin & Nagai, 2017, *Nature*](https://doi.org/10.1038/nature22799)).

### Methodological Inspiration & Prior Art

Several strictly opt-in RELION-5 Neon extensions and clean-room `relion_neon_diag` diagnostics draw conceptual and workflow inspiration from the broader cryo-EM methodology literature and widely used software ecosystems, including **CryoSPARC** (Structura Biotechnology Inc.; [Punjani et al., 2017, *Nature Methods*](https://doi.org/10.1038/nmeth.4169); [Punjani, Zhang & Fleet, 2020, *Nature Methods*](https://doi.org/10.1038/s41592-020-00990-8)). In particular:

- **Per-particle intensity scaling (`--per_particle_scale`)** builds on RELION's Bayesian framework and native `_rlnCtfScalefactor` column ([Scheres, 2012](https://doi.org/10.1016/j.jsb.2012.09.006)) while drawing conceptual inspiration from CryoSPARC's per-particle scale factor optimization ([Punjani et al., 2017](https://doi.org/10.1038/nmeth.4169); [Punjani, Zhang & Fleet, 2020](https://doi.org/10.1038/s41592-020-00990-8)).
- **Dynamic auto-masking (`--dynamic_automask`)** builds directly on RELION's standard real-space solvent masking (`autoMask`: low-pass filter, thresholding, Euclidean dilation, raised-cosine soft edge) and phase-randomized solvent-corrected FSC ([Chen et al., 2013](https://doi.org/10.1016/j.ultramic.2013.06.004)), conceptually inspired by iterative dynamic masking workflows in cryo-EM refinement (it performs standard real-space solvent masking only and does not implement adaptive local cross-validation filtering / Non-Uniform Refinement).
- **Focused COM-pivoted RAM-subtracted refinement (`--focused_mask`)** builds on RELION signal subtraction ([Bai et al., 2015](https://doi.org/10.7554/eLife.11182)), localized reconstruction ([Ilca et al., 2015](https://doi.org/10.1038/ncomms9843)), and Multi-Body refinement ([Nakane et al., 2018](https://doi.org/10.7554/eLife.36861)), alongside workflow inspiration from mask-centered fulcrum pivoting and on-the-fly subtraction in local refinement ([Punjani, Zhang & Fleet, 2020](https://doi.org/10.1038/s41592-020-00990-8)).
- **Orientation diagnostics and rebalancing (`relion_neon_diag orient`)** provide independent clean-room implementations of 3DFSC and Wadell sphericity ([Tan et al., 2017](https://doi.org/10.1038/nmeth.4347); [Wadell, 1935](https://doi.org/10.1086/624298)), SCF / SCF\* ([Baldwin & Lyumkis, 2020](https://doi.org/10.1016/j.pbiomolbio.2019.09.002); [Baldwin & Lyumkis, 2021](https://doi.org/10.1016/j.pbiomolbio.2020.06.003)), volume-weighted conical and toroidal directional FSC metrics (`cFAR` and `Relative Signal` / `tFAR`, addressing preferred-orientation diagnostic concepts discussed in [Peretroukhin, McLean & Punjani, 2026, *bioRxiv*](https://doi.org/10.64898/2026.08.11.744264)), and Friedel-ASU Fibonacci angular rebalancing (`orient --rebalance`).
- **Spatially regularized per-particle defocus (`--reg_defocus_sigma` / `--reg_defocus_plane`)** extends RELION CtfRefine ([Zivanov et al., 2018](https://doi.org/10.7554/eLife.42166); [Zivanov et al., 2020](https://doi.org/10.1107/S2052252520000081)) using robust Huber-IRLS 2D plane fitting ([Huber, 1964](https://doi.org/10.1214/aoms/1177703732)) and optional CTFFIND5 tilt/thickness priors ([Elferich et al., 2024](https://doi.org/10.7554/eLife.97227)), conceptually related to spatially smooth micrograph defocus modeling in cryo-EM (e.g., [Tegunov & Cramer, 2019](https://doi.org/10.1038/s41592-019-0580-y)).

All such features in RELION-5 Neon are independent clean-room GPL-2.0-or-later implementations written from scratch for RELION's Bayesian architecture and contain no code copied from CryoSPARC or any proprietary software. *CryoSPARC* is a trademark of Structura Biotechnology Inc.; RELION-5 Neon is an independent open-source project and is not affiliated with, endorsed by, or sponsored by Structura Biotechnology Inc.
