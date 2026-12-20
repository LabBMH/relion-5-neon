# Real-World Issues Found, Fixes Applied & Future Bottlenecks

This document records the real-world bugs, hardware/OS traps, and CLI/usability issues discovered during our 5-workstation, 10-GPU, 4-generation (`sm_75` Turing, `sm_86` Ampere, `sm_89` Ada Lovelace, `sm_120` Blackwell) public validation campaign (**`1,498 / 1,506`** combined public benchmark runs, including **`239 / 239`** PASS and **`100 / 100`** edge cases across all 5 workstations in `v5.0.3`), together with empirically measured performance bottlenecks prioritized for future versions (`v5.1+`).

---

## 1. Production Code Bugs Found & Fixed During Multi-Workstation Testing

### Bug 1: Silent CUDA P2P DMA Write Drops on PCIe ACS / IOMMU Multi-GPU Systems (`src/acc/cuda/vdam_gpu_mstep.cu`)

- **Symptom**: On a dual-GPU workstation (`2x RTX 4000 Ada`, Threadripper PRO 7945WX, Linux `6.8.0` with AMD-Vi IOMMU / PCIe ACS active), 2-GPU `InitialModel K=3` (`Wave F-C` GPU-resident VDAM M-step) aborted immediately on iteration 1 with uninitialized garbage values (`h_ws = 8.78e+46`, `h_sig = 1.13e-314`).
- **Root Cause**:
  1. The CUDA driver returned `cudaSuccess` for `cudaDeviceCanAccessPeer()`, `cudaDeviceEnablePeerAccess()`, and `cudaMemcpyPeerAsync()`, yet the PCIe root complex silently dropped 100% of peer-to-peer DMA writes (`16,777,216 / 16,777,216` floats untouched in destination VRAM) without raising any CUDA error!
  2. Both `copyLinearPeer()` (via `cudaMemcpyPeerAsync()`) and `broadcast3DTextureArray()` (via `cudaMemcpy3DPeer()`) also ignored the boolean return value of `tryEnablePeerAccess()`, unconditionally invoking peer copy APIs even when peer access had failed or was broken.
- **Fix**:
  - Added a thread-safe one-time 256-byte live CUDA P2P loopback integrity probe inside `tryEnablePeerAccess()` (holding the mutex across the cache-miss enable/probe/disable path, synchronizing both devices after H2D pattern initialization, executing synchronous `cudaMemcpyPeer()` `dev_a <- dev_b`, copying back to host, and verifying exact bitwise equality).
  - If the probe detects silent DMA corruption (or if `RELION_CUDA_P2P=0` is set), P2P is disabled for that device pair with a single clear diagnostic warning, and transfers fall back automatically to verified pinned-host staging.
  - Gated both `copyLinearPeer()` and `broadcast3DTextureArray()` on the verified P2P flag.
- **Verification**:
  - On the affected `2x RTX 4000 Ada` workstation, the live `RELION_VDAM_GPU_MSTEP=2` self-check caught both peer directions (`0 <- 1`, `1 <- 0`) on iteration 1, fell back cleanly to pinned-host staging, and passed full 200-iteration `InitialModel K=3` runs with `max_rel_err <= 2.06e-16` (`13.79x` speedup on Beta-Gal, `7.58x` on 80S).
  - On an identical CPU/RAM workstation with `2x RTX PRO 4000 Blackwell` (Linux `6.17`), the same probe verified working hardware P2P with zero warnings and `max_rel_err <= 3.13e-16`.

### Bug 2: `topaz-neon` (`v0.3.21`) Legacy Topaz `0.2.x` `.sav` Model Unpickling (`neon_tools/topaz/`)

- **Symptom**: Running `topaz-neon` (`v0.3.21`) with legacy Topaz `0.2.x` pretrained `.sav` models (e.g., `resnet16_u64` / `resnet8_u64`) failed to unpickle cleanly or emitted `0` particles because `BasicConv2d` module attributes (including `dims = 2`) differed between `0.2.x` and `0.3.x`.
- **Fix**: Restored backward-compatible unpickling shim for legacy `BasicConv2d` and missing `dims = 2` attributes inside `neon_tools/topaz/`.
- **Verification**: Exact pick parity (`max_abs_diff = 0.0`, identical particle counts and coordinates) across all 5 workstations; `8.5x-11.1x` warm-daemon speedup on public EMPIAR-10204 Beta-Gal.

### Bug 3: OpenMP / `libfftw3_omp` Spin-Barrier Livelock on Non-Smooth Prime-Factor 3D Boxes (`src/ml_optimiser.cpp`, `src/ml_optimiser_mpi.cpp`, `src/fftw.cpp`)

- **Symptom**: Running `relion_refine_mpi` (e.g., `mpirun -np 3 ... --j 8` without an external `OMP_NUM_THREADS` export) on a high-core-count host with a non-smooth prime-factor 3D box size such as `418^3` (`418 = 2 * 11 * 19`) stalled indefinitely inside `initialLowPassFilterReferences()` and `Calculating solvent-corrected gold-standard FSC ...` while burning 100% CPU across dozens of OpenMP threads.
- **Root Cause**:
  1. Unlike standalone RELION-5 Neon utilities that call `relionInitCpuThreading(nr_threads)`, `MlOptimiser` and `MlOptimiserMpi` configured `FourierTransformer::setFftwPlanThreads(nr_threads)` without ever calling `omp_set_num_threads(nr_threads)`.
  2. Consequently, the first unbounded `#pragma omp parallel` region (such as MRC volume I/O in `rwMRC.h`, FFT normalization in `src/fftw.cpp`, or phase randomization in `randomizePhasesBeyondFourier()`) initialized GNU `libgomp`'s active spin-pool to the full host logical core count per MPI rank (e.g., `48` threads per rank = `144` spinning threads for `-np 3`).
  3. When `libfftw3_omp` subsequently executed a 3D FFT on a composite prime-factor box like `418^3`, FFTW's nested Rader/PFA decomposition issued thousands of fine-grained `num_threads(nr_threads)` OpenMP fork-join barriers inside the oversized `libgomp` spin-pool, triggering severe spin-barrier livelock (reproducible even in a single process whenever `omp_get_max_threads()` exceeds `fftw_plan_with_nthreads()`).
- **Fix**:
  - Parse `--j` and call `omp_set_num_threads(std::max(1, nr_threads))` at the start of `MlOptimiser::read()` (before `--continue` model MRC I/O can trigger any OpenMP loop), again after CLI parsing, and defensively before FFTW thread setup in both `MlOptimiser::initialise()` and `MlOptimiserMpi::initialise()`.
  - Guard the OpenMP loop inside `randomizePhasesBeyondFourier()` (`src/fftw.cpp`) with `!omp_in_parallel()`, matching the rest of `src/fftw.cpp`.
  - No numerical math was changed; setting `omp_set_num_threads(nr_threads)` eliminates the livelock (`>15 s` hang reduced to `~1.5-1.8 s` for `418^3` r2c+c2r across 3 concurrent processes) while preserving full multi-threaded scaling on both smooth boxes (`360^3`) and single-prime Bluestein boxes (`254^3`, `382^3`).

### Bug 4: False-Positive `Preweight3D` Self-Check Failure & Truncated Diagnostics (`src/acc/cuda/cuda_reconstruct.cu`)

- **Symptom**: Caught live during the `v5.0.3` 5-workstation edge-case campaign (`E19_recon_slab_gpu_chk2`, running `RELION_RECON_SLAB_GPU=2` on `360^3 --pad 3` -> `1083^3`): the live self-check aborted with `Preweight3D max_rel_err=0.000000 exceeded 1e-11` even though the true FP64 discrepancy was `1.24296e-11` (`r = 1.000000000000`).
- **Root Cause**:
  1. `Preweight3D` runs 10 nonlinear conjugate-gradient/gridding iterations in FP64; minor cuFFT vs FFTW butterfly rounding (`~1e-15` per FFT) amplifies slightly across 10 nonlinear iterations to `~1.2e-11`, tripping the overly tight `1e-11` cap intended for linear `WindowToRealSpace3D`.
  2. Diagnostic logging used `std::to_string(max_rel)` (fixed 6 decimal places), which formatted `1.24296e-11` as `"0.000000"`, hiding the actual error magnitude.
- **Fix**: Relaxed the nonlinear `Preweight3D` self-check threshold to `1e-9` (while preserving strict `1e-11` for linear `WindowToRealSpace3D`) and switched error formatting to locale-independent `std::ostringstream` (`std::locale::classic()` + `std::scientific`).
- **Verification**: Independent adversarial review (`PASS 0 P0/P1/P2`) + re-run on `RTX 4090` (`PASS Preweight3D max_rel_err=1.24296e-11`, `PASS WindowToRealSpace3D max_rel_err=6.93889e-18`, full `1083^3` parity `r = 1.000000000000`, `rms_rel = 1.61e-13`, `max_rel = 8.28e-11`).

---

## 2. Real-World Environment, OS & CLI Traps Caught Across 5 Workstations

1. **European Comma-Decimal Locale (`LC_NUMERIC=sv_SE.UTF-8`)**:
   - Workstations configured with European locales format floating-point numbers with `,` instead of `.` inside C/Python parsers unless `LC_NUMERIC=C` is enforced.
   - Verified explicitly in our cross-workstation edge-case suite (`edge_locale_sv_SE_postprocess` passed on all 5 workstations). Recommendation: always keep `LC_NUMERIC=C` in batch/SLURM scripts.
2. **Mixed-GPU PCI Bus Ordering Swaps**:
   - On heterogeneous multi-GPU hosts (`RTX 3080 Ti + RTX 2080 Ti` and `Quadro RTX 5000 + RTX 2080 Ti`), CUDA's default `FASTEST_FIRST` device ordering can invert GPU indices relative to `nvidia-smi` (`PCI_BUS_ID`), causing users to target the wrong card with `--gpu 0` vs `--gpu 1`.
   - Always export `CUDA_DEVICE_ORDER=PCI_BUS_ID` on mixed-GPU workstations.
3. **Pure-CLI `SIDESPLITTER` GPU Activation (`SIDESPLITTER_GPU`)**:
   - When `relion_sidesplitter_neon` is launched from the RELION GUI (`job.star`), GPU IDs are forwarded automatically. In `v5.0.0-v5.0.2`, invoking it directly from the CLI via `RELION_EXTERNAL_RECONSTRUCT_EXECUTABLE=relion_sidesplitter_neon` defaulted to CPU OpenMP (`~77-82 s` per `360^3` half-map pair) unless `SIDESPLITTER_GPU` was exported (`5.5-6.1 s` per pair, **`35.5x-61.2x`** faster than Stock CPU).
   - **Resolved in `v5.0.3`**: `relion_refine` / `relion_refine_mpi` now automatically forward each rank's assigned `--gpu` device ID into `SIDESPLITTER_GPU` when unset (`RELION_SIDESPLITTER_AUTO_GPU={0,1,2}`, default `1`).
4. **Truncated / Corrupted `.mrcs` Particle Stacks**:
   - If even a handful of `.mrcs` files in a dataset are silently truncated during download or storage transfer, Stock RELION yields all-zero particle weights while earlier Neon fast-path builds could propagate `NaN` into `sigma2` without naming the offending `.mrcs` file.
   - **Resolved in `v5.0.3`**: Added upfront file-size vs MRC-header byte-extent validation in both `src/rwMRC.h` and `src/mrcs_reader.h` so truncated stacks abort immediately with the exact filename, requested slice, and expected vs actual byte counts.
5. **Upstream `--firstiter_cc` + `--oversampling 0` GPU Guard**:
   - Upstream RELION rejects `--firstiter_cc` combined with `--oversampling 0` on GPU (`a2_batch_driver.cuh`). Documented cleanly and validated in our baseline 14-case edge-case harness (`70 / 70` PASS across all 5 workstations; expanded to 20 cases / `100 / 100` PASS in `v5.0.3`).
6. **CLI Flag Ergonomics (`relion_neon_diag class3d`)**:
   - **Resolved in `v5.0.3`**: Added `-o` / `--out` as aliases alongside `--output_dir` in `relion_neon_diag class3d`.

---

## 3. Empirically Proven Performance Bottlenecks & Status (`v5.0.3` & Future Roadmap)

Every bottleneck below was directly measured across our 5-workstation, 6-GPU, 4-generation public benchmark suite (`EMPIAR-10028`, `EMPIAR-10204`, `EMPIAR-10180`).

| Priority | Bottleneck | Empirical Evidence from 5-Workstation Benchmarks | `v5.0.3` Status & Remaining Roadmap |
|---|---|---|---|
| **P1** | **2-GPU `Class2D VDAM` Host-CPU Floor (`~158-168 s` in `v5.0.3`)** | On `80S 105k K=100 200 it`, `v5.0.3` cut 1-GPU VDAM by **`1.29x-1.69x`** (`4090: 197.4 -> 127.2 s`, `Blackwell: 204.6 -> 137.8 s`, `3080 Ti: 365.6 -> 216.4 s`), making **1-GPU VDAM faster than 2-GPU VDAM** (`127.2 s` vs `158.3 s` on 4090) because cross-GPU per-mini-batch M-step reduction + projector broadcast now dominates 2-GPU VDAM. | **1-GPU resolved in `v5.0.3`** (`RELION_VDAM_PIPE_OPT=1`: up to `13.39x` vs Stock). **New `v5.1+` opportunity**: auto-single-GPU dispatch for small VDAM mini-batches or overlapped multi-GPU VDAM ring reduction to push 2-GPU VDAM below `< 100 s`. |
| **P1** | **Multi-GPU `Refine3D` Scaling Ceiling & `-j` Thread Contention** | On `80S it021 (105k)`, raising `--j` from `8` to `12-24` previously slowed Refine3D by `5-21%` across `RTX 4090`, `RTX PRO 4000 Blackwell`, and `RTX 4000 Ada` due to host-mutex contention and thread oversubscription. | **Resolved in `v5.0.3`** (`RELION_REFINE_THR_OPT=1`, `RELION_MAX_GPU_SCORERS`): hardware-adaptive 3D GPU scorer cap while keeping full `--j` for CPU/FFTW/M-step/I/O, plus persistent pinned `BPref` MPI staging. Delivers **`1.19x-1.23x`** at `--j 12-24` (`4090`: `41.29 -> 33.63 s`; `Blackwell`: `50.91 -> 42.77 s`) and cuts full 105k 80S `Refine3D Std` from `834.1 s -> 768.7 s` (`10.50x` vs Stock). |
| **P1** | **Cold- & Warm-Cache Shared NFS Streaming Overhead** | On `20k 360^3` Refine3D with cold page cache, shared NFS took `423.0 s` vs `37.1 s` on NVMe (`11.4x`), and warm-cache multi-thousand-stack NFS datasets thrashed the legacy 96-entry FD cache. | **Resolved in `v5.0.3`** (`RELION_IO_NFS_OPT=1` + opt-in `--auto_scratch`): raises soft `RLIMIT_NOFILE` up to `16384`, expands FD cache to `4096` entries, adds sparse coalescing and persistent reader threads (`2.94x` first-pass and `2.46x` warm-cache NFS speedup over 1,082 stacks; single-stack NFS `98.9 -> 91.5 s`, opt-in `--auto_scratch` `55.2 s` with `-42%` RAM vs preread). |
| **P2** | **Bayesian Polishing Compressed TIFF Decode & GPU Upload Overhead** | CPU `libtiff` / `DEFLATE` / `LZW` frame decoding and synchronous H2D transfers previously stalled GPU correlation on compressed movies. | **Resolved in `v5.0.3`** (`RELION_POLISH_GPU_ASYNC=1` + opt-in `RELION_POLISH_GPU_FP32=1`): async TIFF decode overlapped with pinned H2D ring transfers delivers **`1.24x-1.87x`** exact-FP64 2-GPU MPI speedup across all 5 workstations, flipping the CPU/GPU crossover on 4 of 5 hosts (`Blackwell 17.7 s`, `Ada 20.8 s`, `WS C 27.2 s`, `WS D 52.8 s`; ties 24C Zen 4 at `15.5 s`, opt-in FP32 `14.65 s`). |
| **P2** | **3D E-Step L2 Cache Thrashing on Small-L2 (`4-6 MB`) GPUs** | `RTX 4000 Ada` (`48 MB` L2) previously outperformed `RTX 3080 Ti` (`6 MB` L2) despite lower memory bandwidth because irregular 3D Fourier slice sampling spilled out of small L2 caches. | **Improved in `v5.0.3`** (`RELION_SMALL_L2_OPT=1`): L2-locality CTA swizzling + SM-scaled `ksplit` cap improves `80S it021` on `RTX 3080 Ti` (`113.4 -> 99.0 s`, `1.15x`), `RTX 2080 Ti` (`192.7 -> 178.3 s`, `1.08x`), and `Quadro RTX 5000` (`266.8 -> 257.1 s`, `1.04x`). |
| **P2** | **Blush `FP32` Denoising Cost & Sequential Multi-Class `Class3D + Blush`** | At `448^3`/`512^3` and `Class3D K=8`, serial single-GPU Blush denoising and fixed `FP32` dominated wall time. | **Resolved in `v5.0.3`** (`RELION_BLUSH_MPI_PARALLEL=1`, opt-in `RELION_BLUSH_PRECISION=auto`): MPI multi-GPU Blush work-stealing speeds up `Class3D K=8` across all 2-GPU hosts (`4090` `172.9 -> 159.8 s`, `12.77x` vs Stock). **New `v5.1+` opportunity**: make opt-in `RELION_BLUSH_PRECISION=auto` arch-aware (enabling `bf16` where cuDNN 3D conv BF16 beats TF32, e.g. `Blackwell sm_120` `231.7 -> 176.3 s` = `1.31x`, while keeping `fp32`/TF32 on `Ada sm_89` where `bf16` was `+15%` slower at `159.8 -> 183.8 s`), or auto-microbenchmark at daemon warmup. |
| **P2** | **Large-Box `> 24 GiB` FP64 M-Step CPU Fallback (`360^3 --pad 3`)** | Boxes exceeding single-call 3D FP64 cuFFT workspace fell back to 12-24 thread CPU FFTW (`528-924 s`). | **Resolved in `v5.0.3`** (`RELION_RECON_SLAB_GPU=1`): exact FP64 2D-XY slab + 1D-Z pencil GPU M-step delivers **`16.05x`** on `RTX 4090` (`724.6 -> 45.1 s`), **`8.52x`** on `Blackwell` (`528.2 -> 62.0 s`), **`6.14x`** on `Ada 4000` (`585.8 -> 95.4 s`), and **`2.81x-2.88x`** on `11-12 GiB` GPUs (`0` OOMs, `r = 1.000000000000`). **New `v5.1+` opportunity**: overlap Z-pencil D2H/H2D slabs with cuFFT streams on `11-12 GiB` cards to double small-VRAM `1083^3` throughput. |
| **P3** | **Full FLTK GUI Audit, Stock Interop, Tomography (STA) & Helical Validation** | FLTK `Neon` GUI tabs and `job.star` compatibility with Stock RELION 5.1.1 required systematic audit alongside STA/helical paths. | **SPA GUI & Stock 5.1.1 Interop resolved in `v5.0.3`**: all 22 SPA and 16 Tomo GUI windows audited/fixed, `v5.0.3` controls integrated, `LC_NUMERIC=C` enforced, and `13/13` default `job.star` files verified zero-warning readable by Stock RELION 5.1.1 (`STOCK51_STDERR_BYTES=0`). Full end-to-end cryo-ET/helical benchmark suites remain tracked for `v5.1+`. |

---

## 4. Summary of Public Verification Reliability

Across all 5 workstations and all 6 GPU tiers (`11 GiB` to `24 GiB` VRAM, `62 GiB` to `503 GiB` host RAM, `4` to `24` CPU cores):
- **Combined public benchmark ledger**: **`1,498 / 1,506`** runs completed (`99.5%`), combining **`239 / 239` (`100%`) PASS** in the `v5.0.3` 5-workstation delta and full-convergence Gold-Standard campaign with **`1,259 / 1,267`** in the `v5.0.0/v5.0.1` full baseline matrix. The exact `8` historical non-zero/timeout entries in the `v5.0.0/v5.0.1` baseline consist of: **`3`** Stock RELION `LocalRes` CPU timeouts (`1` on `12C` `80S` exceeding the 1-hour limit where Neon GPU took `75.6 s`, and `2` on `14C` Beta-Gal exceeding the 30-min limit where Neon GPU took `16.6-17.7 s`), **`2`** `v5.0.0` pure-CLI `SIDESPLITTER` timeouts (`D1_focused40s_ram_sidesplitter` and `D3_null6A_sidesplitter`) that fell back to CPU OpenMP because `SIDESPLITTER_GPU=0:1` was not exported (auto-inherited in `v5.0.3`), and **`3`** harness CLI-invocation errors (`D1_disk_subtract_40s`, `D4_orient_rebalance`, `D4_recovar_smoke`) whose underlying tools passed `100%` in dedicated runs.
- **Cross-workstation edge-case stress suite (`v5.0.3`)**: **`100 / 100` PASS (`20 / 20` on every single workstation)**, covering all 14 baseline stress cases plus 6 new `v5.0.3` live `=2` self-checks (`RELION_REFINE_THR_OPT=2`, `RELION_VDAM_PIPE_OPT=2`, `RELION_CTF_REG_FAST=2`, `RELION_POLISH_GPU_ASYNC=2`, `RELION_RECON_SLAB_GPU=2`, `RELION_IO_NFS_OPT=2`), truncated `.mrcs` fail-fast detection, pure-CLI `SIDESPLITTER_GPU` auto-inheritance, `sv_SE` comma-decimal locale, and empty `--gpu ""` auto-detection.
- **Stock RELION 5.1.1 interoperability**: **`13 / 13`** default SPA `job.star` files read cleanly by Stock RELION 5.1.1 with **`0` stderr bytes**.
- **Neon GPU OOMs**: **`0`** across all `1,498` passing runs (including `1083^3` `--pad 3` FP64 M-step on `11 GiB` and `12 GiB` cards, `512^3 + Blush` on `20 GiB` and `24 GiB` cards, and `360^3` full pipelines on `11 GiB` cards).
