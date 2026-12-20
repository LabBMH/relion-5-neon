# Real-World Issues Found, Fixes Applied & Future Bottlenecks

This document records the real-world bugs, hardware/OS traps, and CLI/usability issues discovered during our 5-workstation, 10-GPU, 4-generation (`sm_75` Turing, `sm_86` Ampere, `sm_89` Ada Lovelace, `sm_120` Blackwell) public validation campaign (`1,259 / 1,267` public benchmark runs, `70 / 70` edge cases across all 5 workstations), together with empirically measured performance bottlenecks prioritized for future versions (`v5.1+`).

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

---

## 2. Real-World Environment, OS & CLI Traps Caught Across 5 Workstations

1. **European Comma-Decimal Locale (`LC_NUMERIC=sv_SE.UTF-8`)**:
   - Workstations configured with European locales format floating-point numbers with `,` instead of `.` inside C/Python parsers unless `LC_NUMERIC=C` is enforced.
   - Verified explicitly in our cross-workstation edge-case suite (`edge_locale_sv_SE_postprocess` passed on all 5 workstations). Recommendation: always keep `LC_NUMERIC=C` in batch/SLURM scripts.
2. **Mixed-GPU PCI Bus Ordering Swaps**:
   - On heterogeneous multi-GPU hosts (`RTX 3080 Ti + RTX 2080 Ti` and `Quadro RTX 5000 + RTX 2080 Ti`), CUDA's default `FASTEST_FIRST` device ordering can invert GPU indices relative to `nvidia-smi` (`PCI_BUS_ID`), causing users to target the wrong card with `--gpu 0` vs `--gpu 1`.
   - Always export `CUDA_DEVICE_ORDER=PCI_BUS_ID` on mixed-GPU workstations.
3. **Pure-CLI `SIDESPLITTER` GPU Activation (`SIDESPLITTER_GPU`)**:
   - When `relion_sidesplitter_neon` is launched from the RELION GUI (`job.star`), GPU IDs are forwarded automatically. When invoked directly from the CLI via `RELION_EXTERNAL_RECONSTRUCT_EXECUTABLE=relion_sidesplitter_neon` without a `job.star`, it currently defaults to CPU OpenMP (`~77-82 s` per `360^3` half-map pair) unless `SIDESPLITTER_GPU=0:1` (or `SIDESPLITTER_GPU=0` for 1-GPU) is exported (`5.5-6.1 s` per pair, **`35.5x-61.2x`** faster than Stock CPU).
   - **Action item for v5.1**: Auto-inherit `--gpu` device IDs from parent `relion_refine` into the `relion_sidesplitter_neon` subprocess environment so CLI users get GPU SIDESPLITTER out of the box without needing an extra environment variable.
4. **Truncated / Corrupted `.mrcs` Particle Stacks**:
   - If even a handful of `.mrcs` files in a dataset are silently truncated during download or storage transfer, Stock RELION yields all-zero particle weights while Neon's fast path can propagate `NaN` into `sigma2` on iteration 1 without naming the offending `.mrcs` file.
   - **Action item for v5.1**: Add a lightweight upfront file-size vs MRC-header byte-length check in `rwMRC.h` / `MrcsFastReader` so truncated stacks abort immediately with the exact filename and expected vs actual byte count.
5. **Upstream `--firstiter_cc` + `--oversampling 0` GPU Guard**:
   - Upstream RELION rejects `--firstiter_cc` combined with `--oversampling 0` on GPU (`a2_batch_driver.cuh`). Documented cleanly and validated in our 14-case edge-case harness (`70 / 70` PASS across all 5 workstations).
6. **CLI Flag Ergonomics (`relion_neon_diag class3d`)**:
   - `relion_neon_diag class3d` currently expects `--output_dir` while other subcommands accept `-o` / `--out`. Adding `-o` as an alias across all `relion_neon_diag` subcommands is tracked for v5.1.

---

## 3. Empirically Proven Performance Bottlenecks & Future Roadmap (`v5.1+`)

Every bottleneck below was directly measured across our 5-workstation, 6-GPU, 4-generation public benchmark suite (`EMPIAR-10028`, `EMPIAR-10204`, `EMPIAR-10180`).

| Priority | Bottleneck | Empirical Evidence from 5-Workstation Benchmarks | Target Fix for `v5.1+` |
|---|---|---|---|
| **P1** | **2-GPU `Class2D VDAM` Host-CPU Floor (`~164 s`)** | On `80S 105k K=100 200 it`, 2-GPU Neon VDAM runs in **`164.2 s` (`2x 4090`)**, **`164.4 s` (`2x PRO 4000 Blackwell`)**, and **`164.3 s` (`2x 4000 Ada`)** -- identical to the tenth of a second across 3 different GPU tiers! Meanwhile 1-GPU scales (`197 s / 205 s / 206 s`) and 4-core CPU takes `615 s`. The wall is single-rank host-CPU batch orchestration, particle staging, and per-mini-batch sync between iterations. | Async double-buffered CPU-to-GPU mini-batch pipeline, persistent GPU-resident particle ring buffer for VDAM mini-batches, and reducing per-iteration host synchronization barriers. |
| **P1** | **Multi-GPU `Refine3D` Scaling Ceiling & `-j` Thread Contention** | On `80S it021 (105k)`, `2x RTX 4090` (`34.7 s`) is `1.59x` faster than `1x RTX 4090` (`55.0 s`), well below ideal `2.0x`. Across all three 2-GPU hosts (`4090`, `Blackwell`, `4000 Ada`), raising `--j` from `8` to `12` **slows** Refine3D by `5-21%` (`+4.7%` on `4000 Ada` `51.9 -> 54.3 s`, `+20.4%` on `Blackwell` `42.3 -> 50.9 s`, `+20.8%` on `4090` `34.2 -> 41.3 s`) due to host-mutex contention and OpenMP/MPI oversubscription, and running 2 MPI ranks per GPU (`-np 5 -j 4`) slows runs by `26-39%`. | Lock-free per-thread E-step queues, overlapping MPI half-map reduction/M-step with GPU cleanup, and automatic `--j` capping warning when `-j > 8` per GPU rank. |
| **P1** | **Cold-Cache Shared NFS `11.4x` Streaming Penalty** | On `30k 360^3` 3-iter Refine3D with page cache evicted (`drop_caches`), Neon NVMe streaming takes **`37.1 s`** vs **`423.0 s`** on shared NFS (`11.4x` slower!), and even NFS `--preread_images` takes **`144.7 s`** (`4.1x` slower than NVMe `35.3 s`). Because Neon makes GPU compute `6-15x` faster, storage latency immediately dominates whenever particles live on NFS without `--scratch_dir`. | Add an opt-in `--auto_scratch` mode (automatic NVMe staging + cleanup when free scratch space exceeds stack size) and background asynchronous prefetch of upcoming `.mrcs` stacks during iteration 1. |
| **P2** | **Bayesian Polishing Compressed TIFF Decode & GPU Upload Overhead** | On 24C Zen 4 (`--j 24`), Neon CPU polishing (`15.4 s`) beats 2-GPU MPI (`19.2 s`). On 12C Zen 4 at strictly matched `--j 12`, CPU (`23.8-24.7 s`) is near parity with 2-GPU MPI (`22.4-26.9 s`), while using hyperthreads (`--j 24`) drops CPU to `18.4-18.7 s`, ahead of 2-GPU MPI. On a 4C CPU (`Core i7-7700K`), 2-GPU MPI (`69.3 s`) beats CPU (`74.5 s`). Profiling shows CPU `libtiff` / `DEFLATE` / `LZW` frame decoding and PCIe H2D upload dominate runtime before GPU correlation begins. | Overlap multi-threaded TIFF strip decoding directly with asynchronous pinned-memory H2D transfers into a rolling GPU frame ring buffer; evaluate `nvCOMP` / GPU-side decompression for uncompressed/LZW K3 TIFFs. |
| **P2** | **3D E-Step L2 Cache Thrashing on Small-L2 (`4-6 MB`) GPUs** | On `80S it021`, `RTX 4000 Ada` (`48 MB` L2, `91.0 s`) beats `RTX 3080 Ti` (`6 MB` L2, `113.4 s`) despite lower peak FP32 TFLOPS and memory bandwidth, and `RTX 3080 Ti` (`113.4 s`) beats `RTX 2080 Ti` (`5.5 MB` L2, no TF32, `192.7 s`) by `1.70x`. High-frequency 3D Fourier slice extraction (`get2DFourierTransform`) has irregular 3D texture/volume access patterns that spill out of `4-6 MB` L2 caches. | Orientation-sorted / Z-order (Morton) coarse projection batching so threads within a warp sample spatially coherent regions of the 3D Fourier volume, improving L2 hit rate on Turing and Ampere GPUs. |
| **P2** | **Blush `FP32` Denoising Cost & Sequential Multi-Class `Class3D + Blush`** | All public benchmarks run Blush at stock-identical `FP32` (`RELION_BLUSH_PRECISION=fp32`, `use_amp=False`). At `448^3`/`512^3` and `Class3D K=8`, Blush 3D UNet inference becomes a large fraction of wall time (`512^3` Blush `123 s` vs Std `81 s` on `2x 4090`; `274 s` vs `106 s` on `2x 4000 Ada`). In `Class3D K=8`, classes are denoised serially on one daemon GPU per rank instead of distributed dynamically across all idle GPUs. | Dynamic work-stealing across all daemon GPUs for `Class3D` multi-class Blush calls, plus rigorous Gold-Standard parity validation of opt-in `BF16` inference on Ampere/Ada/Blackwell Tensor Cores. |
| **P3** | **Full FLTK GUI Audit, Tomography (STA) & Helical Validation** | All `1,259` public benchmark runs and `70/70` edge cases were executed via CLI on SPA datasets. The partially reworked FLTK `Neon` GUI tabs and STA/helical code paths have not yet undergone systematic end-to-end verification. | Dedicated GUI end-to-end test matrix (`job.star` round-tripping, daemon lifecycle, dark/HiDPI scaling) and separate cryo-ET / helical regression test suites. |

---

## 4. Summary of Public Verification Reliability

Across all 5 workstations and all 6 GPU tiers (`11 GiB` to `24 GiB` VRAM, `62 GiB` to `503 GiB` host RAM, `4` to `24` CPU cores):
- **Public benchmark matrix**: **`1,259 / 1,267`** runs completed (`99.4%`). The exact `8` non-zero/timeout entries consist of: **`3`** Stock RELION `LocalRes` CPU timeouts (`1` on `12C` `80S` exceeding the 1-hour limit where Neon GPU took `75.6 s`, and `2` on `14C` Beta-Gal exceeding the 30-min limit where Neon GPU took `16.6-17.7 s`), **`2`** Neon pure-CLI `SIDESPLITTER` timeouts (`D1_focused40s_ram_sidesplitter` and `D3_null6A_sidesplitter`) that fell back to CPU OpenMP because `SIDESPLITTER_GPU=0:1` was not exported (Trap #3 above), and **`3`** harness CLI-invocation errors (`D1_disk_subtract_40s`, `D4_orient_rebalance`, `D4_recovar_smoke`) whose underlying tools passed `100%` in dedicated runs.
- **Cross-workstation edge-case stress suite**: **`70 / 70` PASS (`14 / 14` on every single workstation)**, covering stacked opt-in features (`--per_particle_scale` + Blush + `--dynamic_automask`, PPS + SIDESPLITTER + DynMask, Focused 40S RAM-subtraction + PPS + Blush), tiny 400-particle `Class3D K=12` / `VDAM K=50` / `InitialModel K=4` live `=2` self-checks, bidirectional `Neon -> Stock -> Neon` STAR/checkpoint handoff, `CtfRefine --bfac_minres`, `--reg_defocus_sigma 0`, unbinned `360^3` `float16` `--sbs` polishing, GPU polishing live `=2` self-check, `sv_SE` comma-decimal locale, and empty `--gpu ""` auto-detection.
- **Neon GPU OOMs**: **`0`** across all `1,259` runs (including `512^3 + Blush` on `20 GiB` and `24 GiB` cards and `360^3` full pipelines on `11 GiB` and `12 GiB` cards).
