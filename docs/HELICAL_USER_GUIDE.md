# Helical Reconstruction User Guide

> **Navigation:** [README](../README.md) | [SPA User Guide](SPA_USER_GUIDE.md) | [Cryo-ET / STA User Guide](STA_USER_GUIDE.md) | [Benchmarks](BENCHMARKS.md) | [Technical Overview](TECHNICAL_OVERVIEW.md) | [Issues & Bottlenecks](ISSUES_AND_BOTTLENECKS.md)

This guide is a practical, job-by-job reference for running **helical cryo-EM reconstruction** with **RELION-5 Neon `v5.1.0`**. It covers every newly accelerated helical GPU and CPU stage, exact CLI flags and `RELION_HELIX_*=0|1|2` self-check toggles, upstream Stock RELION 5.1.1 helical bug fixes (`RELION_HELIX_STOCK_BUG_COMPAT=0|1`), `v5.0.10-v5.1.0` helical hardening and GPU unlocks (`relion_helix_inimodel2d`, `RELION_INIT_PAR` helical priors, `relion_particle_symmetry_expand --helix` `z = 0` retention, `v5.1.0` fused single-upload GPU `relion_helix_toolbox --impose`/`--search` and 3D helical VDAM GPU M-step including `--helical_symmetry_search`), and validated public benchmarks on **EMPIAR-10020** (Tobacco Mosaic Virus, TMV), **EMPIAR-10230** (Alzheimer's Tau paired helical filaments, PHF), and **EMPIAR-10019** (VipA/VipB contractile sheath).

---

## 1. Quick-Start Rules & Key Differences from Stock RELION 5.1.1

### Recommended Shell Environment
```bash
unset LC_ALL
export LC_NUMERIC=C                   # Prevents locale comma-decimal STAR corruption (e.g. sv_SE, de_DE)
export CUDA_DEVICE_ORDER=PCI_BUS_ID   # Matches --gpu IDs to nvidia-smi ordering on mixed-GPU hosts
# Optional: persistent local NVMe cache for remote NFS/NAS projects
export RELION_LOCAL_CACHE_DIR=/local_nvme/relion_cache
```

### Five Global Changes Every Helical User Should Know
1. **Full GPU + CPU Helical Pipeline Coverage (Default ON for `relion_refine`, Opt-In `--gpu` for Utilities)**:
   - `relion_refine[_mpi] --helix` (`Class2D` EM & VDAM, `Class3D` aligned & `--skip_align`, `Refine3D` with `--helical_symmetry_search`) automatically activates Neon's batched 2D/3D GPU engines (`A2_2D`, `E1_2D`, GPU-resident VDAM M-step, `E1`/`E2` with helical prior bucketing, `H7-S10`, FP64 GPU helical symmetrization and local twist/rise search) when `--gpu` is passed, and Neon's 3-tier runtime **AVX-512 / AVX2+FMA / scalar** CPU refinement engine when running CPU-only.
   - `relion_preprocess[_mpi] --helix --gpu`, `relion_autopick[_mpi] --LoG --gpu`, `relion_autopick[_mpi] --helix --gpu`, and `relion_helix_toolbox --gpu` stay strictly CPU-only unless `--gpu` is explicitly passed.
2. **Dynamic VRAM Allocation (No `--free_gpu_memory` Tuning Needed)**:
   - Helical `Class2D` EM/VDAM (`K=25`) peak VRAM drops from `22.03 GiB` in Stock 5.1.1 to **`1.19-1.21 GiB`**, and full converged helical TMV `Refine3D` (`260^3` with `--helical_symmetry_search`) drops from `22.04 GiB` to **`4.24 GiB`**, enabling helical runs on `11-12 GiB` GPUs without OOMs.
3. **Upstream Stock RELION 5.1.1 Helical Bug Fixes (`RELION_HELIX_STOCK_BUG_COMPAT=0|1`)**:
   - Five upstream Stock RELION 5.1.1 helical edge-case math/index bugs (in `src/helix.cpp`, `src/healpix_sampling.cpp`, `src/helix_inimodel2d.cpp`, and `src/autopicker.cpp`) are fixed ON by default (`RELION_HELIX_STOCK_BUG_COMPAT=0`).
   - Set `RELION_HELIX_STOCK_BUG_COMPAT=1` to restore exact bug-for-bug Stock RELION 5.1.1 helical behavior when auditing legacy projects.
   - On seeded fixed-half-set **EMPIAR-10020** TMV helical `Refine3D` (`--helical_symmetry_search`), untouched Stock RELION 5.1.1 `relion_postprocess` yields **`4.65 A`** for Stock 5.1.1, **`4.65 A`** for `v5.0.9` (`COMPAT=1`, Map CC vs Stock = **`0.999583`**), and **`4.57 A`** for `v5.0.9` default (`COMPAT=0`, Map CC vs Stock = **`0.999530`**, CC vs `COMPAT=1` = **`0.999761`**).
4. **Live Numerical Self-Checks (`=2`) & Stock Parity Escape Hatch**:
   - Every helical optimization exposes `0=off`, `1=on` (default), `2=live self-check` (`RELION_HELIX_OPT`, `RELION_HELIX_GPU_OPT`, `RELION_HELIX_SYM_GPU`, `RELION_HELIX_CPU_OPT`), and honors `RELION_STOCK_PARITY=1`.
5. **Stock RELION 5.1.1 Interoperability**:
   - All helical STAR columns (`rlnHelicalTubeID`, `rlnHelicalTrackLengthAngst`, `rlnAnglePsiPrior`, `rlnAngleTiltPrior`, `rlnAnglePsiFlipRatio`) and default `job.star` files remain 100% compatible with Stock RELION 5.1.1 (all `45/45` active SPA + Tomo default `job.star` files open with 0 warnings).

---

## 2. Master At-a-Glance Helical Pipeline Table

| Stage | Binary | GPU Flag | CPU Threading / SIMD | Key Speedup vs Stock 5.1.1 (Public Helical Datasets) | Self-Check Env |
|---|---|---|---|---|---|
| **AutoPick (LoG / Helical Template)** | `relion_autopick[_mpi]` | **New opt-in `--LoG --gpu`**, template `--helix --gpu` | OpenMP `--j` + fused FOM | **`13.05x`** 1-GPU / **`24.16x`** 2-GPU MPI (`60` Tau AD mics, LoG GPU; matching coords, `59/60` byte-exact STARs); **`10.98x`** VipA/VipB | `RELION_AUTOPICK_LOG_GPU=0\|1\|2`, `RELION_AUTOPICK_CPU_OPT=0\|1\|2` |
| **Helical Segment Extract** | `relion_preprocess[_mpi] --helix` | **New opt-in `--gpu`** (FP64 rotated strip ramp/norm/dust) | OpenMP `--j` + fast MRCS I/O | TMV 14 mics: **`8.02x`** CPU / **`10.18x`** GPU; Tau AD 60 mics: **`4.66x`** CPU / **`13.12x`** GPU | `RELION_HELIX_GPU_OPT=0\|1\|2`, `RELION_PREPROCESS_OPT=0\|1\|2` |
| **Helical `Class2D` (EM & VDAM)** | `relion_refine[_mpi] --helix` | Standard `--gpu` (`0` or `0:1` / `0,1`) | 3-tier AVX-512 / AVX2 / scalar CPU | Tau AD `K=25`: **`4.45x`** EM (`18.5x` less VRAM), **`5.19x`** VDAM (`18.2x` less VRAM); TMV: **`6.26x-6.71x`** 2-GPU | `RELION_HELIX_OPT=0\|1\|2`, `RELION_HELIX_CPU_OPT=0\|1\|2` |
| **2D Helical Initial Model** | `relion_helix_inimodel2d` | CPU (lock-free OpenMP) | `--j` pre-padded FFTW + lock-free alignment | Tau AD `K=25` class averages: **`3.00x`** (`0.75 -> 0.25 s`) | `RELION_HELIX_CPU_OPT=0\|1\|2` |
| **Helical `Class3D` (Align & `--skip_align`)** | `relion_refine[_mpi] --helix` | Standard `--gpu` (full-GPU `--skip_align` unlocked) | 3-tier AVX-512 / AVX2 / scalar CPU | Unlocks `E1`/`E2` prior bucketing, `H7-S10`, GPU `--skip_align`, MPI Blush, and GPU helical symmetrization | `RELION_HELIX_OPT`, `RELION_HELIX_SYM_GPU`, `RELION_SKIP_ALIGN_EXT` |
| **Helical `Refine3D` (`--helical_symmetry_search`)** | `relion_refine[_mpi] --helix` | Standard `--gpu` (`0:1` MPI) | 3-tier AVX-512 / AVX2 / scalar + OpenMP sym | Converged TMV 2-GPU MPI: **`8.57x`** on 2x RTX 4090 (`5.2x` less VRAM), **`6.37x-6.43x`** seeded on 2x Blackwell (`4.57-4.65 A`, `CC=0.99958`), **`7.02x`** on 2x Ada 4000 | `RELION_HELIX_OPT`, `RELION_HELIX_GPU_OPT`, `RELION_HELIX_SYM_GPU` |
| **Helical Toolbox (`--impose`, `--search`)** | `relion_helix_toolbox` | **New opt-in `--gpu`** (FP64 single-upload GPU search in `v5.1.0`) | **New `--j`** OpenMP real-space & CC search | `260^3` real TMV volume (`v5.1.0`): `--impose` **`6.36x`** CPU(16t) / **`5.95x`** GPU (`CC = 0.99999999`); `--search` **`10.70x`** CPU(16t) / **`11.88x`** GPU (exact 6-digit twist/rise match) | `RELION_HELIX_CPU_OPT=0\|1\|2`, `RELION_HELIX_GPU_OPT=0\|1\|2` |
| **Helical Mask / PostProcess / Reconstruct** | `relion_mask_create`, `relion_postprocess`, `relion_reconstruct` | Opt-in `--gpu` (FP64) | OpenMP `--j` + fused `applyHelicalSymmetry` | Full FP64 GPU utilities + helical Z-windowed `PostProcess` + fused helical backprojection | `RELION_RECON_CPU_OPT=0\|1`, `RELION_HELIX_CPU_OPT=0\|1\|2` |

---

## 3. Job-by-Job Helical Reference

### 3.1 Helical Auto-Picking (`relion_autopick[_mpi]`)
- **LoG GPU Picking (`--LoG --gpu`, Wave 5)**: Accelerates Laplacian-of-Gaussian autopicking on GPU (single-GPU or multi-GPU MPI) with automatic per-device semaphore allocation guarding (`CudaDeviceSemGuard`) so concurrent MPI ranks sharing `11-12 GiB` GPUs never collide during cuFFT planning. Verified matching coordinate parity (`59/60` byte-exact STAR files on 60 mics; `12/12` byte-exact on 2-GPU hosts) on **EMPIAR-10230** Tau AD (`60` micrographs: `447.25 s` Stock CPU -> **`34.28 s`** 1-GPU [**`13.05x`**] / **`18.51 s`** 2-GPU MPI [**`24.16x`**]) and **EMPIAR-10019** VipA/VipB (`97.18 -> 8.85 s`, **`10.98x`**).
- **Helical Template Picking (`--helix --gpu`)**: Replaces redundant host-side FOM/psi sweeps with a single GPU combined-FOM reduction kernel (`cuda_autopicker.cu`) while preserving exact helical track-length and curvature filtering.

**CLI Example (2-GPU MPI LoG autopicking):**
```bash
mpirun --bind-to none -np 2 relion_autopick_mpi \
  --i CtfFind/job003/micrographs_ctf.star --odir AutoPick/job004/ \
  --pickname autopick --LoG --LoG_diam_min 100 --LoG_diam_max 200 \
  --LoG_adjust_threshold 0 --gpu "0:1"
```

### 3.2 Helical Segment Extraction (`relion_preprocess[_mpi] --helix`)
- **Opt-In FP64 GPU Helical Extraction (`--helix --gpu`)**: Performs helical tube start-to-end segmentation, rotated background-strip plane ramp subtraction (`--bg_radius` / `--helical_outer_diameter`), per-segment normalization, and dust removal in double precision on GPU (`src/acc/cuda/cuda_preprocess.cu`).
- **Accelerated CPU Helical Extraction (`--helix --j <N>`)**: Uses Neon's multi-threaded micrograph reader pool, flat-loop border statistics, and buffered MRCS writer (`4.66x-8.02x` faster than Stock CPU without touching any GPU).

**CLI Example (GPU helical segment extraction from start-end coordinates):**
```bash
relion_preprocess \
  --i CtfFind/job003/micrographs_ctf.star \
  --coord_dir ManualPick/job004/ --coord_suffix _manualpick.star \
  --part_star Extract/job005/particles.star --part_dir Extract/job005/ \
  --extract --extract_size 260 --norm --bg_radius 110 --white_dust -1 --black_dust -1 \
  --helix --helical_outer_diameter 200 --helical_nr_asu 3 --helical_rise 1.408 \
  --from_startend --helical_bimodal_angular_priors --j 12 --gpu 0
```

### 3.3 Helical `Class2D` (EM & VDAM) and `relion_helix_inimodel2d`
- **Helical `Class2D` EM & VDAM (`--helix --gpu`)**: Unlocks Neon's batched 2D GPU engines (`A2_2D`, `D10_2D`, `E1_2D`, `BP8_2D`) and GPU-resident FP64 VDAM M-step for helical segments (`--psi_step`, `--bimodal_psi`, `--helical_outer_diameter`), cutting Tau AD `K=25` runtime by **`4.45x`** (EM) and **`5.19x`** (VDAM) while reducing peak VRAM from `22.03 GiB` to **`1.19-1.21 GiB`**.
- **2D Helical Initial Model (`relion_helix_inimodel2d`)**: Eliminates per-thread FFT allocation and lock contention inside `HelixAligner::expectation`, running **`3.00x`** faster (`0.75 -> 0.25 s` on 25 Tau AD 2D class averages) with bit-exact model output (`RELION_HELIX_CPU_OPT=2` PASS).

### 3.4 Helical `Class3D` & `Refine3D` (`--helix`, `--helical_symmetry_search`)
- **E-Step Unlocks**: Removes legacy `if (!do_helix)` guards safely so helical `Class3D` and `Refine3D` benefit from `E1`/`E2` local prior bucketing (respecting `--sigma_psi`, `--sigma_tilt`, `--sigma_rot`, `--helical_keep_tilt_prior_fixed`, and `--bimodal_psi`), `H7-S10` device-resident transforms, full-GPU `--skip_align` (both 2D and 3D), and parallel startup noise initialization.
- **Zero-Allocation Helical Prior Selection (`src/healpix_sampling.cpp`)**: Eliminates millions of temporary heap allocations inside 3D helical prior orientation filtering on every iteration.
- **GPU & OpenMP Helical Symmetrization + Local Twist/Rise Search (`src/acc/cuda/cuda_helix.cu`, `src/helix.cpp`, `src/backprojector.cpp`)**:
  - `softMaskOutsideMapForHelix` (2D & 3D, exact 2-pass background average + noise fill on GPU and flat 3x3 CPU loop).
  - `imposeHelicalSymmetryInRealSpace` (FP64 trilinear GPU kernel & OpenMP CPU loop).
  - `localSearchHelicalSymmetry` (batched GPU `calcCCofHelicalSymmetry` & OpenMP CPU twist/rise grid search).
  - Fused `hh`-inner `BackProjector::applyHelicalSymmetry` (cuts Fourier helical symmetrization memory passes in both CPU and GPU M-steps).
  - Also accelerates Cryo-ET / STA helical particle reconstruction in `relion_tomo_reconstruct_particle --gpu`.

**CLI Example (2-GPU MPI Helical `Refine3D` with local helical symmetry search):**
```bash
mpirun --bind-to none -np 3 relion_refine_mpi \
  --o Refine3D/job010/run --auto_refine --split_random_halves \
  --i Select/job009/particles.star --ref InitialModel/job008/init.mrc --ini_high 25 \
  --ctf --flatten_solvent --zero_mask --particle_diameter 240 \
  --helix --helical_outer_diameter 200 --helical_nr_asu 3 --helical_z_percentage 0.3 \
  --helical_twist_initial 22.03 --helical_rise_initial 1.408 \
  --helical_symmetry_search --helical_twist_min 21.5 --helical_twist_max 22.5 \
  --helical_rise_min 1.35 --helical_rise_max 1.47 \
  --sigma_tilt 5 --sigma_psi 3.333 --sigma_rot 0 \
  --oversampling 1 --healpix_order 2 --auto_local_healpix_order 4 \
  --offset_range 5 --offset_step 2 --sym C1 --low_resol_join_halves 40 \
  --norm --scale --j 8 --pool 30 --pad 2 --gpu "0:1"
```

### 3.5 Helical Toolbox (`relion_helix_toolbox`)
- Newly supports **`--j <N>`** (OpenMP parallel CPU execution) and opt-in **`--gpu <id>`** (FP64 CUDA execution) for `--impose` (real-space helical symmetry imposition) and `--search` (local twist/rise search). In `v5.1.0`, GPU `--search` uploads the volume once, evaluates all twist/rise candidates directly on GPU via fused warp-reduced FP64 correlation kernels, and supports 3D helical VDAM GPU M-steps (including `--helical_symmetry_search`) inside `relion_refine --grad --helix`.
- On a real `260^3` TMV reconstruction (`v5.1.0`, `16T` CPU / `RTX 4090`):
  - `--impose`: Stock `3.413 s` -> **`0.537 s`** CPU (`--j 16`, **`6.36x`**) / **`0.573 s`** GPU (`--gpu 0`, **`5.95x`**, `CC = 0.99999999`).
  - `--search`: Stock `10.493 s` -> **`0.981 s`** CPU (`--j 16`, **`10.70x`**) / **`0.883 s`** GPU (`--gpu 0`, **`11.88x`**, exact 6-digit twist `21.5945 deg` / rise `1.38233 A`).
  - Inside iterative `relion_refine --gpu`, the CUDA context is already resident and `RELION_HELIX_SYM_GPU=1` eliminates D2H/H2D round-trips.

---

## 4. Helical Runtime Toggles & Self-Checks

| Environment Variable | Default | Meaning (`0` = off, `1` = on, `2` = live self-check) |
|---|---|---|
| `RELION_HELIX_OPT` | `1` | Master toggle for helical `relion_refine` GPU/CPU pipeline unlocks (`0`/`1`/`2`). |
| `RELION_HELIX_GPU_OPT` | `1` | GPU helical kernels (`softMaskOutsideMapForHelix`, GPU helical extract, GPU autopick FOM, `0`/`1`/`2`). |
| `RELION_HELIX_SYM_GPU` | `1` | FP64 GPU real-space & Fourier helical symmetry imposition and local twist/rise search (`0`/`1`/`2`). |
| `RELION_HELIX_CPU_OPT` | `1` | OpenMP CPU helical masking, symmetry imposition/search, `relion_helix_inimodel2d`, and zero-alloc prior selection (`0`/`1`/`2`). |
| `RELION_HELIX_STOCK_BUG_COMPAT` | `0` | `0` = fixes for 5 upstream Stock RELION 5.1.1 helical bugs ON (default); `1` = restore exact bug-for-bug Stock 5.1.1 helical behavior. |
| `RELION_STOCK_PARITY` | `0` | Set `1` to disable all Neon mathematical, kernel, I/O, daemon, and `RELION_ALLOC_OPT` allocator optimizations (including all helical optimizations) for Stock parity debugging (`RELION_HELIX_STOCK_BUG_COMPAT` and `RELION_STATIC_GPU_ALLOC` are controlled independently). |

To validate a new helical dataset before a full production run, test 1-2 iterations on a small subset with live self-checks enabled:
```bash
RELION_HELIX_OPT=2 RELION_HELIX_GPU_OPT=2 RELION_HELIX_SYM_GPU=2 \
  relion_refine --i subset.star --helix ... --iter 2 --gpu 0
```
