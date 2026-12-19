# Technical Overview: Differences from Stock RELION 5.1.1

This document describes all strictly math-preserving architectural and performance optimizations in **RELION-5 Neon `v5.0.1`** relative to upstream **Stock RELION 5.1.1** (`3dem/relion` `ver5.1` @ `e7823d26`), organized by cryo-EM subsystem. For strictly opt-in algorithmic extensions (off by default), see [`OPT_IN_ALGORITHMS.md`](OPT_IN_ALGORITHMS.md).

---

## 1. Dynamic GPU VRAM Pool & Cross-Architecture Auto-Dispatch

### 3-Tier Dynamic VRAM Slab Allocator (`src/acc/cuda/cuda_mem_utils.h`, `src/acc/cuda/custom_allocator.cuh`)
Stock RELION pre-allocates nearly all free VRAM on startup (`~23.3 GiB` on a 24 GiB GPU, `~10.8 GiB` on a 12 GiB GPU), causing frequent OOMs during large-box M-steps, Blush calls, or multi-job GPU sharing unless users hand-tune `--free_gpu_memory`.

RELION-5 Neon replaces static pre-allocation with a **0-byte startup, 3-tier dynamic VRAM slab pool**:
- **Tier 1 (Lock-free per-thread stream-ordered cache, `H8-S2`)**: Zero-contention recycling of hot E-step scratch buffers per host thread/stream (`RELION_H8_TCACHE`).
- **Tier 2 (Dynamic slab pool)**: Grows on demand in right-sized slabs and trims idle slabs (`trimIdleSlabs()`) under pressure.
- **Tier 3 (Cross-process PCI-bus `GpuPressureShm`)**: Lightweight SysV shared memory keyed by GPU PCI bus ID lets concurrent RELION processes (or MPI ranks sharing a GPU) coordinate live VRAM budgets without crashing each other.

**Result**: Peak VRAM drops from `22-23 GiB` to `1.6-9.9 GiB` on `360^3` jobs, `512^3 + Blush` runs at `18.2-22.4 GiB` with 0 OOMs across `20-24 GiB` cards, and 11-12 GiB GPUs run full 2D/3D/InitialModel suites with **zero `--free_gpu_memory` flags**.

### Single-Binary Runtime Cross-Architecture Policy (`src/acc/cuda/architecture_policy.h`)
Different NVIDIA architectures have dramatically different L2 cache sizes (`72 MiB` on RTX 4090 `sm_89` vs `6 MiB` on RTX 3080 Ti `sm_86` and `5.5 MiB` on RTX 2080 Ti `sm_75`) and Tensor Core capabilities (no TF32 on `sm_75`). At runtime, RELION-5 Neon inspects each active GPU's compute capability, L2 cache size, and live free VRAM to automatically select:
- TF32+FP32 coarse/local GEMM vs exact FP32 paths (`sm_75` disables TF32 cleanly),
- Small-L2 vs large-L2 fine backprojection and `D9` Z-phase dispatch thresholds,
- Tight-VRAM (`<= 12 GiB`) allocator chunk caps to eliminate allocator sync storms.

---

## 2. 3D Auto-Refine & 3D Classification (`relion_refine[_mpi]`)

### Batched Coarse & Local E-Step Scoring
- **Global Coarse Batched GEMM (`A2` + `A0` + `A7`, `src/acc/cuda/a2_batch_driver.cuh`)**: Packs particle Fourier slices and reference projections into batched cuBLAS / cuBLASLt GEMMs using TF32 Tensor Cores with exact FP32 rescoring of top candidates (`W=30`) and multi-GPU autotuning (`A7`). Adapted from `genisvalentin/relion` and hardened for Neon's dynamic allocator and opt-in flags.
- **Local Prior-Bucketing 2-Band GEMM (`E2`, `src/acc/cuda/e2_local_batch.cuh`)**: Extends batched GEMM acceleration into local angular search iterations by grouping particles with overlapping orientation neighborhoods into shared projection caches, with a 5% rescore circuit breaker and AFIS optics-group `L_mat` batching.
- **Register-Tiled Coarse `diff2` (`K1`/`A3`) & Active-Pixel Lists (`I93-P1`)**: Eliminates redundant zero-frequency work and increases register reuse on non-GEMM paths.

### Sparse Candidate Selection, Batched Fine Scoring & Backprojection
- **GPU O(N) Histogram Thresholding (`D8`, `src/acc/cuda/d8_hist_thresh.cuh`)**: Replaces slow CUB RadixSort + Scan with a 3-pass IEEE-754 histogram threshold + fused ArgMax (adapted from `moritztng/tt-cryo`).
- **GPU Sparse Coarse-to-Fine Candidates (`D10`, `src/acc/cuda/d10_sparse_cand.cuh`)**: Extracts significant coarse orientations directly on GPU, eliminating dense `Mweight` scatter and D2H host syncs.
- **Batched Fine Pipeline (`E1`, `B2-2`, `FD1`/`FD3`/`I82`, `src/acc/cuda/e1_batched_fine.cuh`)**: Precomputes fine shift tables, compacts fine `diff2` jobs, and batches fine tiles (`fineTile <= 4`) across multiple particles simultaneously.
- **Register-Cached Inner-Sphere Backprojection & Grouped Weighted Average (`BP8` + `E3` + `BB7` + `I86-WGRP`, `src/acc/cuda/e3_bp8_inner.cuh`)**: Replicates hot low-frequency inner-sphere shells (`r <= R_inner`) to eliminate atomic contention, uses warp-aggregated column accumulation, and combines with separable Z-phase sums (`D9`, `src/acc/cuda/cuda_kernels/d9_sums_z.cuh`) for wide 2D Cartesian translation grids.
- **Full-GPU `Class3D --skip_align` (`src/acc/cuda/cuda_kernels/skip_align.cuh`)**: Moves the entire alignment-free 3D classification E-step onto GPU with device-resident transforms (`H7-S10`) and FP64 GPU shell reduction (`H14-S2`).

### Exact FP64 GPU M-Step, Symmetrization & Host/MPI Acceleration
- **Exact FP64 GPU `BackProjector::reconstruct()` (`src/acc/cuda/cuda_reconstruct.{h,cu}`)**: Performs gridding, iterative conjugate-gradient weighting, and 3D cuFFT on GPU in exact double precision (`FP64`) matching stock CPU FFTW to machine epsilon.
- **Phased GPU `Projector::computeFourierTransformMap()` & FP64 GPU Point-Group Symmetrization (`I49-S3`)**: Eliminates multi-minute CPU padding/FFT/symmetrization stalls on large boxes (`360^3`-`512^3`).
- **Same-Host Zero-Pack Peer Memory (`D2`, `src/peer_memory.h`)**: Uses Linux `process_vm_readv` for zero-copy same-host MPI `BPref`/`PPref` reduction plus `BPref` skip-zero overwrite.
- **Host Algorithmic Speedups (`D1`, `D3`, `D4`, `D5`, `D6`, `H11`, `BB6`, `I49`)**: Guided self-scheduling MPI pools, sparse `pdf_direction`, 64-direction AABB non-zero-prior pruning, factored `getOrientations`/`generateEulerMatrices`, pruned separable 3D CPU FFTs, sleepy MPI leader (`MPI_Irecv`), cgroup-aware MPI affinity widening, and asynchronous half-map writing.

---

## 3. 2D Classification (`Class2D` VDAM & EM) & `InitialModel` (3D VDAM)

### Batched Multi-Class 2D E-Step Engine (`src/acc/cuda/a2_2d_batch_driver.cuh`, `src/acc/cuda/cuda_kernels/diff2_fine_2d.cuh`, `src/acc/cuda/cuda_kernels/bp8_2d.cuh`)
Stock RELION executes 2D classification at batch size `B=1` with per-particle texture re-fetches and per-particle `cudaStreamSynchronize` stalls. RELION-5 Neon unlocks the full batched GPU pipeline for `refIs3D == false`:
- **`A2-2D`**: Multi-class batched 2D coarse cuBLAS GEMM sharing pre-projected 2D class stacks across particle batches.
- **`D10-2D` & `E1-2D`**: GPU sparse coarse-to-fine candidate extraction and batched 2D fine scoring, eliminating dense `Mweight` D2H syncs.
- **2D Grouped Weighted Average & `BP8-2D`**: Unlocks 2D `wavg_tiled_grp` and launches a single tiled multi-class 2D backprojection kernel instead of `K` tiny per-class launches.

### `InitialModel` (3D VDAM) E-Step & GPU-Resident Multi-GPU VDAM M-Step (`src/acc/cuda/vdam_gpu_mstep.{h,cu}`)
- **Resilient 3D Gradient Batching (`RELION_E2_GRAD_RESILIENT`, `RELION_E2_GRAD_BUCKET`)**: Replaces early-iteration tiny-mini-batch cache thrashing with resilient prior/global batching, lifting batched particle coverage on 80S `InitialModel K=3` from `1.38%` to **`99.9995%`**.
- **Gradient-Enabled `BP8<DO_GRAD>` + `E3` + `i86tab` + `D9`**: Unlocks all fast 3D backprojection and shift-table kernels for `do_grad == true` (hoisting `-ref * sum_w` out of inner loops and removing wasted unused `d_inner` allocations).
- **Cross-Iteration VDAM Look-Ahead Prefetch (`RELION_VDAM_PREFETCH`)**: Overlaps disk reads for iteration `t+1` with GPU compute on iteration `t` even when `subset_size <= nr_pool`.
- **GPU-Resident FP64 VDAM M-Step & Multi-GPU P2P Direct-PPref (`RELION_VDAM_GPU_MSTEP`, `RELION_DIRECT_PPREF_MGPU`)**: Keeps `Igrad1`, `Igrad2`, and `Iref` persistent on GPU in FP64 across all 200 VDAM iterations, performs batched 2D/3D cuFFTs and multi-GPU peer-to-peer reductions directly on device, and eliminates redundant per-iteration `trimIdleSlabs()` and D2H/H2D round-trips (**28.8x-32.8x** faster 3D VDAM M-step, **6.8x-7.3x** faster 2D VDAM M-step).

---

## 4. Bayesian Polishing (`relion_motion_refine[_mpi]`)

RELION-5 Neon ships BOTH a hardened, default-on multi-core CPU polishing engine and an upgraded opt-in `--gpu` polishing engine:

### Hardened CPU Polishing Engine (`src/jaz/single_particle/motion/cpu_polish_{fit,recombine}.cpp`, `m11_*`)
Adapted from `genisvalentin/relion` (`feature/cpu-polishing`, PR #2) and hardened for real-world cryo-EM datasets:
- **Universal Native Movie Format Support**: Handles native `uint16` and `uint8` TIFF movies with `ADOBE_DEFLATE`, `DEFLATE`, `LZW`, or `NONE` compression, including `rowsPerStrip = 1` strips, with **zero offline movie conversion required**.
- **Unbinned & Arbitrary Scaling Parity**: Supports unbinned `outPs == moviePs` (e.g. `360/360`) as well as arbitrary `--window`/`--scale` cropping and `--first_frame`/`--last_frame` ranges (also fixing an upstream Pass-2 `firstFrame` bug).
- **Memory & Multi-Tenant Safety**: Dynamically caps concurrent micrograph workers using live `/proc/meminfo` `MemAvailable` (`capWorkersByRamBudget`), honors SLURM/cgroup CPU affinity (`sched_getaffinity`), supports low-RAM `--sbs` mode (`4.7 GiB` peak RSS), uses `AlignedPlanCache2D::getC2R` and `MrcsBufferedStackWriter`, and falls back cleanly on unsupported edge cases via pre-probing.
- **Verified Determinism**: Delivers **`14.61x`** CPU speedup (`225.6 s -> 15.4 s` at matched `--j 24`) with `0.0` max abs diff across repeat runs (deterministic) and mean particle CC `0.999994` vs Stock RELION 5.1.1, backed by `109` Catch2 unit assertions (`6` test cases) in `tests/cpu_polish_engine.cpp`.
- **Upgraded Opt-In `--gpu` Polishing (`src/acc/cuda/cuda_motion_refine.{h,cu}`, `src/jaz/single_particle/motion/motion_estimator.cpp`)**
- **Fused FP64 Cropped Cross-Correlation (`RELION_POLISH_GPU_CROP_CC`)**: Computes cropped FP64 cross-correlation maps directly on GPU with automatic out-of-bounds full-frame fallback.
- **Dual-Slot VRAM-Resident Ping-Pong Pipeline (`RELION_POLISH_GPU_PIPE`)**: Overlaps strip-parallel multi-handle CPU TIFF decode with GPU FFT/CC compute and uses a dynamic up-to-8 GiB VRAM movie cache + in-order FCC reorder buffer, achieving **`11.76x`** speedup on 2-GPU MPI (`19.2 s` vs `225.6 s` Stock) and beating 4C CPU on legacy low-core hosts (`69.3 s` vs `74.5 s`).

---

## 5. Preprocessing, Picking, Multi-Body, Utilities & Streaming I/O

- **Fast Streaming I/O (`src/mrcs_reader.h`, `src/mrcs_writer.h`, `src/pool_prefetch.h`, `src/fftw_plan_cache.h`)**: Parallel `--scratch_dir` staging, asynchronous `--pool` prefetching with `MrcsFastReader`, atomic `MrcsBufferedStackWriter`, aligned FFTW plan caching, and multi-core strip-parallel TIFF/EER/MRC decoding. On large stacks (`105k`, `~55 GiB`), streaming from local NVMe outperforms `--preread_images` by **44%** while cutting host RAM by **2.6x-3.1x** (on smaller `30k` stacks, local NVMe streaming and preread are near parity, `37.1 s` vs `35.3 s`).
- **Persistent Daemons (`src/blush_daemon.{h,cpp}`, `src/topaz_daemon.{h,cpp}`)**: Eliminates repeated Python/PyTorch cold-start overhead and network-storage temp-file storms via `/dev/shm` IPC (`Blush` FP32 default) and `AF_UNIX` sockets (`Topaz`).
- **Opt-In GPU SPA Utilities**: Exact GPU acceleration for `MotionCorr` (`--use_own --gpu`, fused real-space interpolation fixing upstream `--no_early_binning --save_noDW` bug), `Extract` (`relion_preprocess`), `Particle Subtract` (**34.5x**, 8T CPU base), `Reconstruct` (**33.4x**, 1T CPU base), `CtfRefine` (**6.29x**, `5.19x-7.04x` across 6 GPUs), `PostProcess` (**4.6x-6.3x**), `LocalRes` (**65.4x**, 4-rank MPI base), `MaskCreate` (**69.0x**), and `AlignSymmetry`.
- **CTFFIND 5.0.2 Native Integration**: Automatic version probing (full 4.1.x compatibility), parsing of tilt angle/axis and ice thickness metadata, `posix_spawnp` + persistent `--batch-stdin` worker pool, `/dev/shm` staging, and dynamic MPI work-stealing.
- **Multi-Body Refinement (`I72-G1`, `src/acc/cuda/i72_obody.cuh`)**: Offloads other-body projection summation to GPU via zero-VRAM complex point evaluation and fixes upstream Multi-Body VRAM/RAM leaks.
- **Core `MetaDataTable` & GUI**: $O(N)$ `compareMetaDataTable` / `removeDuplicatedParticles`, fast `readStarLoop`, and an integrated dark/HiDPI-scalable FLTK GUI exposing all Neon GPU and opt-in algorithmic controls.

---

## 6. Runtime Toggle & Live Self-Check Reference (`RELION_*=0|1|2`)

Every major optimization can be toggled at runtime without recompiling. For toggles supporting `=2`, RELION-5 Neon runs both the optimized path and the reference path side by side and aborts with `REPORT_ERROR` if any numerical discrepancy exceeds tolerance.

| Environment Variable | Default | Subsystem | Description (`0` = off, `1` = on, `2` = live self-check) |
|---|---|---|---|
| `RELION_STATIC_GPU_ALLOC` | `0` | Memory | Set `1` to revert to Stock RELION's static pre-allocated GPU pool. |
| `RELION_H8_TCACHE` | `1` | Memory | Per-thread lock-free stream-ordered GPU allocator cache (`0`/`1`). |
| `RELION_A2_BATCH` | `8` (auto) | 3D E-Step | Global coarse batched GEMM batch size (`0` disables `A2`). |
| `RELION_E2_LOCAL_BATCH` | `1` (auto) | 3D E-Step | Local prior-bucketing 2-band GEMM (`0`/`1`/`2`). |
| `RELION_E1_BATCH_FINE` | `1` | 3D E-Step | Batched fine scoring pipeline (`0`/`1`/`2`). |
| `RELION_D8_HIST_THRESH` | `1` | 3D/2D E-Step | GPU O(N) 3-pass IEEE-754 histogram threshold + ArgMax (`0`/`1`). |
| `RELION_D9_SUMS_Z` | `1` (auto) | 3D E-Step | Separable Z-phase `wavg` / `backproject3D` for wide translations (`0`/`1`/`2`). |
| `RELION_D10_SPARSE_CAND` | `1` | 3D E-Step | GPU sparse coarse-to-fine candidate extraction (`0`/`1`/`2`). |
| `RELION_BP8` / `RELION_E3_BP8_INNER` | `1` | 3D M-Step | Register-cached `BP8` & replicated inner-sphere backprojection (`0`/`1`). |
| `RELION_A2_2D` | `1` | Class2D | Multi-class batched 2D coarse GEMM (`0`/`1`/`2`). |
| `RELION_D10_2D` | `1` | Class2D | GPU sparse 2D coarse-to-fine candidates (`0`/`1`/`2`). |
| `RELION_E1_2D` / `RELION_FINE_2D` | `1` | Class2D | Batched 2D fine scoring & grouped 2D `wavg` (`0`/`1`/`2`). |
| `RELION_BP8_2D` | `1` | Class2D | Tiled multi-class 2D backprojection (`0`/`1`/`2`). |
| `RELION_E2_GRAD_RESILIENT` | `1` | InitialModel | Resilient 3D VDAM global/prior batching (`0`/`1`/`2`). |
| `RELION_E2_GRAD_BUCKET` | `1` | InitialModel | Prior-bucketed VDAM particle ordering (`0`/`1`/`2`). |
| `RELION_BP8_GRAD` | `1` | InitialModel | Gradient-enabled `BP8<DO_GRAD>` + `E3` backprojection (`0`/`1`/`2`). |
| `RELION_VDAM_GPU_MSTEP` | `1` | VDAM M-Step | Persistent GPU-resident FP64 VDAM M-step (`0`/`1`/`2`). |
| `RELION_DIRECT_PPREF_MGPU` | `1` | VDAM M-Step | Multi-GPU peer-to-peer direct projector updates (`0`/`1`/`2`). |
| `RELION_CUDA_P2P` | `1` (auto-probed) | Multi-GPU | Live-verified CUDA P2P transfer enable; set `0` to force pinned-host staging. |
| `RELION_VDAM_PREFETCH` | `1` | VDAM I/O | Deterministic cross-iteration VDAM look-ahead prefetch (`0`/`1`/`2`). |
| `RELION_POLISH_CPU_ENGINE` | `1` | Polishing | Hardened CPU Bayesian Polishing fast-fit & fast-recombine (`0`/`1`/`2`). |
| `RELION_POLISH_GPU_CROP_CC` | `1` | Polishing | Fused FP64 GPU cropped cross-correlation (`0`/`1`/`2`). |
| `RELION_POLISH_GPU_PIPE` | `1` | Polishing | Dual-slot VRAM-resident GPU polishing pipeline (`0`/`1`/`2`). |
| `RELION_PEER_MEMORY` | `1` | MPI | Same-host `process_vm_readv` zero-pack `BPref`/`PPref` reduction (`0`/`1`/`2`). |
| `RELION_REF_PRUNED` / `RELION_WINDOW_PRUNED` | `1` | CPU FFT | Pruned separable 3D forward/inverse CPU FFTs (`0`/`1`/`2`). |
| `RELION_NZP_BBOX` | `1` | Host | 64-direction AABB non-zero-prior pruning (`0`/`1`/`2`). |
| `RELION_BLUSH_NO_DAEMON` | `0` | Blush | Set `1` to disable persistent `/dev/shm` Blush daemon. |
| `RELION_STOCK_PARITY` | `0` | Debug | Set `1` to disable Neon fast paths for stock-parity debugging. |
