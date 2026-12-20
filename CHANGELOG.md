# Changelog

All notable changes in **RELION-5 Neon** relative to upstream **RELION 5.1.1** (`3dem/relion` `ver5.1` @ `e7823d26`) are documented here.

## [v5.0.2] - 2026-12-20

Bug-fix and build-portability release integrating community PR #1 (`@genisvalentin`) and fixing a critical OpenMP / `libfftw3_omp` threading livelock on non-smooth prime-factor 3D boxes.

### Fixed
- **OpenMP / `libfftw3_omp` spin-barrier livelock on non-smooth prime-factor 3D boxes (`src/ml_optimiser.cpp`, `src/ml_optimiser_mpi.cpp`, `src/fftw.cpp`)**: `relion_refine` and `relion_refine_mpi` previously set `FourierTransformer::setFftwPlanThreads(nr_threads)` without calling `omp_set_num_threads(nr_threads)`, causing unbounded `#pragma omp parallel` loops to spawn full-host `libgomp` spin-pools per MPI rank and livelock `libfftw3_omp` inside `initialLowPassFilterReferences()` and solvent-corrected gold-standard FSC on composite prime-factor boxes (e.g. `418^3`, where `418 = 2 * 11 * 19`). Now clamps and applies `omp_set_num_threads(nr_threads)` from `--j` at the start of `MlOptimiser::read()` (before `--continue` MRC I/O), after CLI parsing, and defensively in `MlOptimiser::initialise()` / `MlOptimiserMpi::initialise()`, and guards `randomizePhasesBeyondFourier()` with `!omp_in_parallel()`. Strictly math-preserving.
- **CUDA 11.x `nvcc` build compatibility (PR #1, `@genisvalentin`) (`src/acc/acc_ml_optimiser_impl.h`)**: Added an empty statement `(void)0;` between a range-based `for` loop and `#pragma omp critical(AccMLO_global)` in `finalizeStoreWeightedSumsBatch()` so CUDA 11.x `cudafe++` does not attach the pragma to `}` (e.g. Pascal `sm_60` builds with CUDA 11.1 + GCC 8.5).
- **Parallel build race with own-built FFTW (PR #1, `@genisvalentin` + follow-up) (`src/apps/CMakeLists.txt`)**: Added explicit `own_fftw_lib` / `own_fftwf_lib` dependencies for `relion_gpu_base_objs`, `relion_gpu_util`, `relion_jaz_gpu_util`, `relion_gui_lib`, `relion_sycl_util`, `refine_pps_exp`, and `refine_pps_exp_mpi` so parallel builds with `FORCE_OWN_FFTW=ON` / `AMDFFTW` wait for `fftw3.h` installation.

### Documentation
- Documented `GCC >= 8` (`<charconv>`) requirement and `OMPI_CXX` / `OMPI_CC` cluster guidance in `docs/BUILD_AND_INSTALL.md`.
- Added `OMP_WAIT_POLICY=PASSIVE` guidance for high-core-count multi-rank MPI hosts in `docs/PERFORMANCE_TUNING.md` and recorded the OpenMP / `libfftw3_omp` livelock root cause and fix in `docs/ISSUES_AND_BOTTLENECKS.md`.

## [v5.0.1] - 2026-12-19

Bug-fix and public-validation release following a 5-workstation, 10-GPU, 6-GPU-tier, 4-NVIDIA-architecture (`sm_75`/`86`/`89`/`120`) public benchmark and edge-case stress campaign (`1,259 / 1,267` runs, `70 / 70` edge cases, `0` Neon GPU OOMs).

### Fixed
- **Silent CUDA P2P DMA write drops on PCIe ACS / IOMMU multi-GPU hosts (`src/acc/cuda/vdam_gpu_mstep.cu`)**: Added a thread-safe, mutex-guarded one-time 256-byte live CUDA P2P loopback integrity probe in `tryEnablePeerAccess()` with explicit device synchronization after H2D initialization. Automatically disables broken peer access with a clear diagnostic warning and falls back to verified pinned-host staging; exposes `RELION_CUDA_P2P=0` runtime override; gates both `copyLinearPeer()` and `broadcast3DTextureArray()` on verified P2P.
- **Topaz `0.2.x` `.sav` checkpoint compatibility (`neon_tools/topaz/`)**: Restored backward-compatible unpickling defaults (`BasicConv2d`, `dims = 2`) for legacy Topaz `0.2.x` pretrained models under Topaz `v0.3.21` (`max_abs_diff = 0.0`).

### Documentation & Public Benchmarks
- Replaced all remaining anonymized validation tables with 100% public **EMPIAR-10028**, **EMPIAR-10204**, and **EMPIAR-10180** measurements across all 6 GPU tiers (`RTX 4090`, `RTX PRO 4000 Blackwell`, `RTX 4000 Ada`, `RTX 3080 Ti`, `RTX 2080 Ti`, `Quadro RTX 5000`), adding Figures 7 & 8 (`Class3D` parameter sweep + `SIDESPLITTER` GPU; silicon scaling unlock + cold-cache NVMe vs NFS) and a side-by-side Stock vs Neon `Class2D VDAM` contact sheet.
- Added [`docs/ISSUES_AND_BOTTLENECKS.md`](docs/ISSUES_AND_BOTTLENECKS.md) documenting real-world bugs caught/fixed, CLI/environment traps, and empirically measured performance bottlenecks prioritized for `v5.1+`.
- Added **EMPIAR-10180** citation ([Plaschka et al., 2017](https://doi.org/10.1038/nature22799)) and updated `docs/TECHNICAL_OVERVIEW.md` with `RELION_CUDA_P2P`.

## [v5.0.0] - 2026-12-18

Initial clean repository release consolidating all strictly math-preserving SPA GPU/CPU performance engines, cross-architecture auto-dispatch, opt-in algorithmic extensions, and companion tool recipes on top of RELION 5.1.1.

### Added
- **Class2D (VDAM & EM) Batched GPU Engine**: Multi-class batched 2D coarse GEMM (`A2-2D`), GPU sparse coarse-to-fine candidate extraction (`D10-2D`), batched 2D fine scoring (`E1-2D` / `fd2fine-2D`), grouped 2D weighted-average (`wavg_tiled_grp`), and tiled multi-class 2D backprojection (`BP8-2D`), delivering up to **9.12x** speedup on `Class2D VDAM` and **3.66x-5.95x** on `Class2D EM`.
- **InitialModel (3D VDAM) Acceleration & GPU-Resident VDAM M-Step**: Resilient 3D gradient batching (`E2` global/prior batching), gradient-enabled `BP8<DO_GRAD>` + `E3` + `i86tab` + `D9`, cross-iteration VDAM look-ahead prefetch, persistent FP64 GPU-resident VDAM M-step (`28.8x-32.8x` faster 3D M-step), and multi-GPU peer-to-peer direct projector updates, delivering up to **10.22x** speedup on `InitialModel K=3`.
- **Hardened CPU + GPU Bayesian Polishing**: Integrated and hardened `genisvalentin/relion` CPU polishing (`feature/cpu-polishing`, PR #2) for native `uint16`/`uint8` `ADOBE_DEFLATE`/`DEFLATE`/`LZW`/`NONE` TIFF movies, `rowsPerStrip = 1`, unbinned outputs (`outPs == moviePs`), dynamic `MemAvailable` worker capping, low-RAM `--sbs` mode, and expanded Catch2 unit tests (`109` assertions in `6` test cases), achieving **15.0x** CPU speedup. Upgraded opt-in `--gpu` polishing with fused FP64 cropped cross-correlation (`RELION_POLISH_GPU_CROP_CC`), dual-slot VRAM-resident ping-pong pipelining (`RELION_POLISH_GPU_PIPE`), dynamic 8 GiB movie cache, and strip-parallel TIFF decode (**12.1x** 2-GPU MPI speedup).
- **Dynamic 3-Tier GPU VRAM Allocator & Single-Binary Cross-Arch Auto-Dispatch**: Zero `--free_gpu_memory` required across `11-24 GiB` GPUs (`sm_75`, `sm_86`, `sm_89`, `sm_120`) with cross-process PCI-bus memory pressure coordination and automatic runtime L2-cache/free-VRAM kernel dispatch.
- **High-Throughput 3D Auto-Refine, Class3D & Multi-Body Engines**: Exact FP64 GPU 3D `BackProjector::reconstruct()`, phased GPU `Projector::computeFourierTransformMap()`, TF32+FP32 batched global & local prior-bucketing GEMM (`A2`/`E2`), batched fine scoring (`E1`/`B2-2`), inner-sphere `BP8` (`E3`), GPU O(N) histogram thresholding (`D8`), separable Z-phase sums (`D9`), sparse coarse-to-fine candidates (`D10`), same-host zero-pack `process_vm_readv` peer memory (`D2`), Multi-Body GPU offload (`I72-G1`), and full-GPU `--skip_align`, delivering up to **9.68x** faster Standard `Refine3D` and **14.64x** faster `Refine3D + Blush`.
- **Full SPA Preprocessing & Utility Acceleration**: Opt-in `--gpu` support for `MotionCorr`, `Extract`, `Subtract`, `Reconstruct`, `CtfRefine`, `PostProcess`, `LocRes`, `MaskCreate`, and `AlignSymmetry`; persistent `/dev/shm` `Blush` and `Topaz` daemons; native `CTFFIND 5.0.2` integration; parallel `--scratch_dir` staging and async `--pool` prefetch.
- **Strictly Opt-In Algorithmic Extensions (OFF by Default)**: Per-particle intensity scaling (`--per_particle_scale`, Lagged-EM & Deep Joint `relion_refine_pps_exp`), Huber-IRLS spatially regularized per-particle defocus (`--reg_defocus_sigma`/`--reg_defocus_plane`), conservative dynamic auto-masking (`--dynamic_automask`), COM-pivoted RAM-subtracted focused refinement (`--focused_mask`, 0 GB disk bloat), Class3D early stopping, and out-of-process companion recipes under `neon_tools/` (`Blush`, `CTFFIND5`, `Topaz`, `pyem`, `SIDESPLITTER`, `spIsoNet`, `RECOVAR`, `relion_neon_diag`).
- **Complete Public Documentation & Unified Benchmarks**: Subsystem-organized technical guides, `CITATION.cff`, and a single reproducible Matplotlib figure suite (`docs/benchmarks/generate_figures.py` + `benchmark_data.json`).
