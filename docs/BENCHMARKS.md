# Benchmarks & Gold-Standard Cryo-EM Verification (`v5.0.0`)

This document reports multi-architecture performance benchmarks, compute vs I/O decompositions, parameter sensitivity sweeps, Gold-Standard cryo-EM parity checks, and visual 2D class cross-validation for **RELION-5 Neon `v5.0.0`** compared against untouched **Stock RELION 5.1.1** (`3dem/relion` `ver5.1` @ `e7823d26`).

All RELION-5 Neon runs used **zero `--free_gpu_memory` flags** (0 OOMs across 11 to 24 GiB GPUs) and a single compiled binary per host architecture set (`sm_89` on Workstation A; unified `sm_75;sm_86` on Workstation B). All figures are generated deterministically from [`docs/benchmarks/benchmark_data.json`](benchmarks/benchmark_data.json) via [`docs/benchmarks/generate_figures.py`](benchmarks/generate_figures.py).

> **Important Scope, Expansion & Open-Data Note:** The numbers below reflect a **limited number of datasets** and a **limited subset of `-np`, `--j`, and `--pool` configurations** on our test workstations. Observed speedups and optimal thread/MPI/pool settings will change depending on particle count, box size, symmetry, angular search regime, GPU L2/VRAM architecture, CPU core count, and storage backend (local NVMe vs shared network NFS). Every speedup ratio in this document is reported strictly against **Stock RELION 5.1.1** (never against earlier internal Neon revisions). Additional 100% public-dataset benchmarks across more GPU/CPU workstation tiers are actively being added, and all final output half-maps, post-processed maps, 2D class stacks, STAR files, and benchmark/validation summaries will be published on **Zenodo** for open inspection.

---

## 1. Benchmark Hardware, Datasets & Run Scope

### Test Workstations

| Specification | **Workstation A** *(2-GPU Ada)* | **Workstation B** *(Cross-Arch Tight-VRAM)* |
|---|---|---|
| **CPU** | AMD Ryzen Threadripper PRO 7965WX (24C / 48T, AVX-512, 128 MiB L3) | Intel Core i9-9940X (14C / 28T, AVX-512, 19.3 MiB L3) |
| **System RAM / `/dev/shm`** | 512 GiB DDR5 (503 GiB usable) / 252 GiB `/dev/shm` | 128 GiB DDR4 (125 GiB usable) / 63 GiB `/dev/shm` |
| **GPU 0** | NVIDIA RTX 4090 (`24 GiB` GDDR6X, Ada `sm_89`, 128 SMs, `72 MiB` L2, TF32) | NVIDIA RTX 3080 Ti (`12 GiB` GDDR6X, Ampere `sm_86`, 80 SMs, `6 MiB` L2, TF32) |
| **GPU 1** | NVIDIA RTX 4090 (`24 GiB` GDDR6X, Ada `sm_89`, 128 SMs, `72 MiB` L2, TF32) | NVIDIA RTX 2080 Ti (`11 GiB` GDDR6, Turing `sm_75`, 68 SMs, `5.5 MiB` L2, FP32) |
| **Local Storage** | PCIe Gen5 NVMe local scratch | PCIe Gen4 NVMe RAID-0 local scratch |
| **OS / Driver / CUDA** | Ubuntu 24.04 LTS / NVIDIA 580.196 / CUDA 12.8.93 | Ubuntu 24.04 LTS / NVIDIA 580.196 / CUDA 12.6.20 |
| **Compiler / MPI / PyTorch** | GCC 13.3.0 / Open MPI 4.1.6 / PyTorch 2.0.1 | GCC 13.3.0 / Open MPI 4.1.6 / PyTorch 2.0.1 |

### Datasets Tested
1. **EMPIAR-10028** (*Plasmodium falciparum* 80S Ribosome): `360px` box (`1.34 A/px`), 105,247 polished particles (Wong et al. 2014, *eLife* 3:e03080).
2. **EMPIAR-10204** (Beta-Galactosidase / RELION 5.0 Tutorial subset): `256px` box, 4,760 particles (`4,452` post-2D subset for cross-arch 2D/InitialModel) and 24 native `uint16` ADOBE_DEFLATE K2 movies from a 200 kV JEOL CRYO ARM 200 (`0.885 A/px`; Kato, Terahara & Namba, `EMD-6840`, https://doi.org/10.6019/EMPIAR-10204).
3. **Anonymized Large-Box & K3 Stress Datasets** *(Sections 6 and 7B only)*: Internal `352^3 / 448^3 / 512^3` single-particle and `5760x4092` K3 movie datasets used to measure large-box VRAM ceilings and picking/extraction/utility speedups vs Stock RELION 5.1.1 until replaced with public EMPIAR equivalents in a future update.

### Representative CLI Parameters Used
- **80S `Refine3D` (`360^3`, 105,247 pts, C1)**: `mpirun -np 3 relion_refine_mpi --auto_refine --split_random_halves --pad 2 --ctf --flatten_solvent --zero_mask --oversampling 1 --healpix_order 2 --auto_local_healpix_order 4 --offset_range 5 --offset_step 2 --sym C1 --particle_diameter 360 --norm --scale --gpu 0:1 --j 8 --pool 128` (either with `--preread_images` for iso-I/O comparison or streaming from local NVMe without `--preread_images`; plus `--blush` where noted).
- **80S `Class2D VDAM` / `EM` (`360px`, 105,247 pts)**: `relion_refine --K 100 --grad --class_inactivity_threshold 0.1 --grad_write_iter 10 --iter 200 --tau2_fudge 2 --particle_diameter 360 --ctf --flatten_solvent --zero_mask --oversampling 1 --psi_step 6 --offset_range 5 --offset_step 1 --norm --scale --pool 100 --j 8 --gpu 0,1` (EM omits `--grad` and runs `--iter 3` on 105k or `--iter 25` on 10k `K=50`).
- **80S `InitialModel K=3` (`360^3`, 105,247 pts)**: `relion_refine --denovo_3dref --grad --K 3 --iter 200 --tau2_fudge 4 --particle_diameter 360 --ctf --flatten_solvent --zero_mask --sym C1 --pool 100 --j 8 --gpu 0,1`.
- **Beta-Gal `Bayesian Polishing` (24 movies, 4,760 pts)**: `relion_motion_refine --i ... --f ... --corr_mic ... --s_vel 0.2 --s_div 5000 --s_acc 2.0 --combine_frames --bfac_minfreq 20 --bfac_maxfreq -1 --j 24` (and `--gpu 0 --j 8` / `mpirun -np 2 ... --gpu 0:1 --j 8` for opt-in GPU polishing; `--params3 --min_p 3000` for training).

---

## 2. Isolating Compute Speedup, Iso-Resolution Iterations & File-Server / Storage Gains

End-to-end wall-time speedups combine **GPU/CPU kernel acceleration**, **M-step / Blush daemon elimination of disk and startup overhead**, and **streaming I/O improvements**. To avoid conflating storage effects with compute speedups, the tables below separate all three explicitly.

### 2A. Iso-I/O (`--preread_images`) vs Local NVMe Streaming (EMPIAR-10028, 2x RTX 4090)

| Benchmark | Run Scope (Iters & Final Res) | Mode | Total Wall | E-Step | M-Step | Startup / Preread / Other | Avg s/iter | Speedup (Wall / Per-Iter) | Peak Host RAM |
|---|---|---|---:|---:|---:|---:|---:|---|---:|
| **80S `Refine3D` Std** | Full (**31 it**, `3.238 A`) | Stock 5.1.1 (`--preread`) | `8,070.1 s` | `7,097 s` | `252 s` | `721 s` | `260.3 s` | `1.00x` baseline | `160+ GiB` |
| **80S `Refine3D` Std** | Full (**29 it**, `3.259 A`) | Neon (`--preread`, `-j 4`, **iso-I/O**) | `988.0 s` | `668 s` | `51 s` | `269 s` | `34.1 s` | **`8.17x`** wall / **`7.64x`** per-iter | `150 GiB` |
| **80S `Refine3D` Std** | Full (**31 it**, `3.238 A`) | Neon (**NVMe stream**, `-j 8 --pool 128`) | `834.1 s` | `548 s` | `53 s` | `233 s` | `26.9 s` | **`9.68x`** wall / **`9.68x`** iso-iter | **`79 GiB`** |
| **80S `Refine3D` + Blush** | Full (**36 it**, `3.216 A`) | Stock 5.1.1 (`--preread`) | `19,759.7 s` | `15,740 s` | `3,151 s` | `869 s` | `548.9 s` | `1.00x` baseline | `256 GiB` |
| **80S `Refine3D` + Blush** | Full (**37 it**, `3.216 A`) | Neon (`--preread`, **iso-I/O**) | `1,600.2 s` | `1,004 s` | `235 s` | `361 s` | `43.2 s` | **`12.35x`** wall / **`12.70x`** per-iter | `155 GiB` |
| **80S `Refine3D` + Blush** | Full (**35 it**, `3.216 A`) | Neon (**NVMe stream**, `-j 8`) | `1,349.5 s` | `830 s` | `233 s` | `286 s` | `38.6 s` | **`14.64x`** wall / **`14.23x`** per-iter | **`84 GiB`** |
| **80S `Class3D` Align Std** | Fixed (**5 it**, `15.56 A`) | Stock 5.1.1 (`--preread`) | `447.0 s` | `358 s` | `17 s` | `72 s` | `89.4 s` | `1.00x` baseline | `150 GiB` |
| **80S `Class3D` Align Std** | Fixed (**5 it**, `15.56 A`) | Neon (`--preread`, **iso-I/O**) | `141.1 s` | `85 s` | `3 s` | `53 s` | `28.2 s` | **`3.17x`** pure compute+M-step | `150.4 GiB` |
| **80S `Class3D` Align Std** | Fixed (**5 it**, `15.56 A`) | Neon (**NVMe stream**, `-j 8`) | `92.2 s` | `77 s` | `3 s` | `12 s` | `18.4 s` | **`4.85x`** total (`-48.9 s` preread saved) | **`53.5 GiB`** |

Key takeaways from separating compute vs storage:
- **Pure compute + M-step speedup (strictly iso-I/O, both reading from RAM via `--preread_images`)**: **`8.17x`** wall (`7.64x` per-iter) on Standard 80S `Refine3D`, **`12.35x`** wall (`12.70x` per-iter, with persistent `/dev/shm` Blush daemon cutting M-step from `3,151 s` to `235 s` = `13.4x`) on `Refine3D + Blush`, and **`3.17x`** on 5-iter `Class3D` (`4.21x` E-step).
- **Additional gain from local NVMe streaming (dropping `--preread_images`)**: Saves another **`154 s` (`1.18x`)** on full 80S `Refine3D` (`988 -> 834 s`), **`251 s` (`1.19x`)** on full `Refine3D + Blush` (`1,600 -> 1,350 s`), and **`48.9 s` (`1.53x`)** on 5-iter `Class3D`, while cutting peak host RAM by **`2.6x-3.1x`**.

### 2B. Fixed-Checkpoint Iso-Resolution Iteration Benchmarks (`RiboG3` & `RiboL22`)

Because auto-refine convergence can vary by 1-2 iterations depending on floating-point rounding order, we also measured fixed-iteration / fixed-checkpoint runs starting from identical input checkpoints at identical resolutions:
- **Global iterations 1-3 (`RiboG3`, fixed `15.075 A`, 105k particles, 2x RTX 4090)**:
  - Neon `--preread_images --j 8 --pool 128`: `111.51 s` total (`56 s` E-step + **`55.5 s` upfront preread**), `150 GiB` RAM.
  - Neon NVMe streaming `--j 8 --pool 128`: **`77.18 s`** total (`58 s` E-step + **`19.2 s` overhead**), `59 GiB` RAM (`1.44x` faster wall time with nearly identical E-step compute, isolating the upfront preread cost cleanly).
- **Single local-search iteration (`RiboL22`, fixed `it021 -> it022` at `4.05378 A`, 105k particles, 2x RTX 4090)**:
  - Optimal `--j 8 --pool 64`: **`33.88 s`** wall (`18 s` E-step, `2 s` M-step).
  - Under-threaded `--j 4 --pool 128`: `40.47 s` (`24 s` E-step); oversubscribed `--j 12 --pool 128`: `41.32 s` (`26 s` E-step, `22%` slower).

### 2C. What Changes for Shared Network File Servers (NFS)

All headline wall-time benchmarks above ran on local NVMe scratch so network jitter would not skew compute comparisons. On shared multi-user network storage (NFS), RELION-5 Neon additionally reduces server load in four concrete ways:
1. **Persistent `/dev/shm` Blush & spIsoNet IPC**: Stock RELION writes and re-reads ~`1.5-2.0 GiB` of uncompressed temporary half-map `.mrc` files per iteration on the project filesystem (`~55-70 GiB` per 35-iter `360^3` Blush refinement; `> 150 GiB` at `512^3`). Neon keeps intermediate regularization tensors in `/dev/shm` RAM, eliminating those network writes completely.
2. **Bounded Sequential Staging (`--scratch_dir` + `MrcsFastReader`)**: Parallel scratch staging defaults to 4 bounded reader threads (matching typical parallel NFS `nconnect=4` mounts) instead of saturating spinning-disk NAS arrays with uncontrolled random reads, and `MrcsBufferedStackWriter` coalesces output writes into 4 MiB sequential buffers.
3. **Zero Disk Bloat Focused Subtraction (`--focused_mask`)**: Performing Gold-Standard half-map signal subtraction on the fly in RAM avoids writing `40-300 GB` of subtracted `.mrcs` particle stacks to network storage.
4. **Native `uint16` Compressed Movie Polishing**: Hardened CPU+GPU polishing reads native `uint16` DEFLATE/LZW TIFF movies directly with strip-parallel I/O, avoiding offline decompression or re-encoding of multi-terabyte movie directories.

---

## 3. Workstation A (2x RTX 4090): Core SPA Benchmarks

![Workstation A 2x RTX 4090 Headline Speedups](benchmarks/fig1_headline_speedups.png)

### 3A. 3D Auto-Refine, Class3D & Utilities (EMPIAR-10028 & EMPIAR-10204)

| Workload (2x RTX 4090, `--pad 2`) | Scope & Iters | Stock 5.1.1 | Neon `v5.0.0` | Speedup | Peak VRAM / Validation |
|---|---|---:|---:|---:|---|
| **80S `Refine3D` Std (NVMe stream)** | Full (`31` vs `31` it) | `8,070.1 s` (`134.5m`) | **`834.1 s` (`13.9m`)** | **`9.68x`** | `9.5 GiB` (vs `23.3G`), `79 GiB` RAM, `3.238 A` |
| **80S `Refine3D` Std (`--preread`, iso-I/O)** | Full (`29` vs `31` it) | `8,070.1 s` (`134.5m`) | **`988.0 s` (`16.5m`)** | **`8.17x`** | `9.5 GiB`, exact Stock PostProcess `3.25946 A` |
| **80S `Refine3D` + Blush (NVMe stream)** | Full (`35` vs `36` it) | `19,759.7 s` (`329.3m`) | **`1,349.5 s` (`22.5m`)** | **`14.64x`** | `84 GiB` vs `256 GiB` RAM (`3.1x` less), `3.216 A` |
| **80S `Class3D` Align Std** (`K=4`, stream) | Fixed (`5` it) | `447.0 s` | **`92.2 s`** | **`4.85x`** | `2.1 GiB` VRAM (`141.1 s` / `3.17x` preread) |
| **80S `Class3D` Align + Blush** (`K=4`, stream) | Fixed (`5` it) | `654.0 s` | **`120.9 s`** | **`5.41x`** | `5.8 GiB` VRAM (`174.9 s` / `3.74x` preread) |
| **80S `Particle Subtract`** (105k `360^2`, `--gpu`) | Full (105,247 pts) | `449.0 s` (`-np 2` CPU) | **`13.0 s`** (`102.8 s` CPU) | **`34.54x`** | `3.9 GiB` VRAM (`4.37x` CPU-only) |
| **Beta-Gal `Refine3D` Std** (`256^3`, 2G / 1G) | Full (`21` vs `21` it) | `570.5` / `684.5 s` | **`119.5` / `153.2 s`** | **`4.77x` / `4.47x`** | `4.0` / `4.7 GiB`, CC `0.999998`, exact `3.064 A` |
| **Beta-Gal `Refine3D` + Blush** (`256^3`, 2G) | Full (`19` vs `19` it) | `859.7 s` | **`147.5 s`** | **`5.83x`** | `7.2 GiB` VRAM, exact `3.064 A` |
| **Beta-Gal `Class3D` Align** (Std / +Blush) | Fixed (`5` it) | `58.2` / `117.3 s` | **`23.5` / `39.6 s`** | **`2.48x` / `2.96x`** | `2.5` / `7.0 GiB` VRAM |

### 3B. `Class2D` (VDAM & EM) & `InitialModel` (3D VDAM) on EMPIAR-10028

| Workload (`--pool 100 --j 8`) | Scope & Iters | Stock 5.1.1 | Neon `v5.0.0` | Speedup | Peak VRAM (Stock -> Neon) | Validation Summary |
|---|---|---:|---:|---:|---|---|
| **80S `Class2D VDAM` 2-GPU** (`K=100`, 105k) | Full (`200` it) | `1,497.55 s` | **`164.20 s`** | **`9.12x`** | `23.3 -> 3.9 GiB` | Best class `10.26 A` vs `11.22 A` Stock; M-step `6.8x` faster |
| **80S `Class2D VDAM` 1-GPU** (`K=100`, 105k) | Full (`200` it) | - | **`256.82 s`** | - | `4.7 GiB` | 1G->2G scaling `1.56x`; M-step `2.0 s` total |
| **80S `Class2D VDAM` 300-iter 2-GPU** (105k) | Full (`300` it) | - | **`227.46 s`** | - | `3.9 GiB` | Converged `12.06 A` |
| **80S `Class2D EM` 2-GPU** (`K=100`, 105k) | Timed (`3` full it) | `1,654.41 s` | **`451.48 s`** | **`3.66x`** | `23.3 -> 3.0 GiB` | Full stack CC **`0.999999`**, exact class match **`99.91%`** |
| **80S `Class2D EM` 25-iter 2-GPU** (`K=50`, 10k) | Full (`25` it) | `491.65 s` | **`82.68 s`** | **`5.95x`** | `23.3 -> 2.7 GiB` | Exact `7.20 A` res; Top-25 class CCs `0.9991-1.0000` |
| **80S `InitialModel K=3` 2-GPU** (105k) | Full (`200` it) | `4,750.55 s` | **`464.69 s`** | **`10.22x`** | `23.3 -> 8.0 GiB` | Batched `99.9995%`; M-step `3.4 s` (`28.8x`); 3D CC `0.965-0.998` |
| **80S `InitialModel K=3` 1-GPU** (105k) | Full (`200` it) | - | **`744.34 s`** | - | `10.6 GiB` | M-step `4.4 s` (`32.8x` faster than CPU M-step) |
| **80S `InitialModel K=1` 1-GPU** (2k, `-j 1`) | Full (`50` it) | `198.58 s` | **`29.97 s`** | **`6.63x`** | `23.9 -> 3.4 GiB` | M-step `86.93 -> 0.36 s` (`240x` vs Stock) |

### 3C. Bayesian Polishing (EMPIAR-10204 Beta-Gal, All 24 Native `uint16` DEFLATE Movies, 4,760 Particles)

| Polishing Mode (Workstation A) | Stock 5.1.1 (CPU) | Neon `v5.0.0` | Speedup vs Stock | Peak RSS | Mean CC vs Stock (24 `.mrcs`) |
|---|---:|---:|---:|---:|---|
| **Apply CPU `--j 24`** (default engine) | `229.94 s` | **`15.33 s`** | **`15.00x`** | `10.2 GiB` | `0.9999937` (`0.0` det. diff) |
| **Apply CPU `--j 8`** | `254.44 s` | **`32.56 s`** | **`7.81x`** | `6.6 GiB` | `0.9999937` (`0.0` det. diff) |
| **Apply CPU MPI `-np 2 --j 8`** | `136.84 s` | **`21.78 s`** | **`6.28x`** | `9.3 GiB` | `0.9999937` (`0.0` det. diff) |
| **Apply CPU Unbinned `360/360` `--j 24`** | - | **`18.06 s`** | - | `10.2 GiB` | `0.999987` min CC |
| **Apply CPU Low-RAM `--sbs` `--j 24`** | `229.94 s` | **`20.93 s`** | **`10.99x`** | **`4.7 GiB`** | `0.9999937` (`0.0` det. diff) |
| **Apply 1-GPU `--gpu 0 --j 8`** (RTX 4090) | `254.44 s` | **`27.42 s`** | **`9.28x`** | `5.4 GiB` | `0.9998298` (`=2` self-check PASS) |
| **Apply 2-GPU MPI `-np 2 --gpu 0:1 --j 8`** | `229.94 s` | **`18.99 s`** | **`12.11x`** | `10.8 GiB` | `0.9997852` |
| **Training `--params3 --min_p 3000 --j 24`** | `979.05 s` | **`134.77 s`** | **`7.26x`** | `21.0 GiB` | Exact `0.45 1290 2.655` |

> **Honest CPU vs GPU Polishing Note:** On high-core-count CPUs (14C-24C), the default multi-core CPU engine (`15.3 s` on 24C; `28.7 s` on 14C) is faster than opt-in `--gpu` polishing (`27.4 s` 1-GPU / `19.0 s` 2-GPU) because compressed TIFF decoding and host-to-device staging dominate wall time once FFTs and L-BFGS are fast. Opt-in `--gpu` polishing is primarily beneficial on lower-core-count CPUs (4C-8C) or shared hosts where CPU threads are scarce.

---

## 4. Cross-Architecture Single-GPU Matrix (11-12 GiB Turing & Ampere GPUs)

![Cross-Architecture Single-GPU Matrix](benchmarks/fig2_cross_architecture_gpus.png)

A single compiled multi-architecture binary (`-DCUDA_ARCH="75;86"`) ran every workload on Workstation B's **RTX 3080 Ti (`12 GiB`, `sm_86`, `6 MiB` L2)** and **RTX 2080 Ti (`11 GiB`, `sm_75`, `5.5 MiB` L2, FP32-only)** with **zero `--free_gpu_memory` flags and 0 OOMs**. Speedups are lower on Turing (`sm_75`) than on Ada (`sm_89`) due to smaller L2 cache (`5.5` vs `72 MiB`) and absence of TF32 Tensor Cores, which is expected:

| Workload (1-GPU / CPU on Workstation B) | Scope | Device | Stock 5.1.1 | Neon `v5.0.0` | Speedup | Peak VRAM (Stock -> Neon) |
|---|---|---|---:|---:|---:|---|
| **Beta-Gal `Refine3D` Std** (`256^3`) | Full (`21` it) | RTX 3080 Ti / 2080 Ti | `1,028.8` / `986.5 s` | **`229.5` / `287.2 s`** | **`4.48x` / `3.43x`** | `2.6` / `1.7 GiB` |
| **Beta-Gal `Refine3D` + Blush** (`256^3`) | Full (`19` it) | RTX 3080 Ti / 2080 Ti | `1,980.8` / `1,862.8 s` | **`283.5` / `430.8 s`** | **`6.99x` / `4.32x`** | 0 OOMs |
| **Beta-Gal `Class3D` Align** (`256^3`) | Fixed (`5` it) | RTX 3080 Ti / 2080 Ti | `118.7` / `134.6 s` | **`48.1` / `59.4 s`** | **`2.47x` / `2.27x`** | 0 OOMs |
| **80S `Refine3D` 20k subset** (`360^3`) | Full convergence | RTX 3080 Ti / 2080 Ti | `5,030.6` / `5,382.3 s` | **`800.1` / `1,221.7 s`** | **`6.29x` / `4.41x`** | CC `0.99859` cross-arch |
| **Beta-Gal `Class2D VDAM`** (`K=100`) | Full (`200` it) | RTX 3080 Ti / 2080 Ti | `554.6` / `608.7 s` | **`63.4` / `73.6 s`** | **`8.75x` / `8.27x`** | `10.8 -> 2.4` / `9.7 -> 2.4 GiB` |
| **Beta-Gal `Class2D EM`** (`K=50`) | Fixed (`5` it) | RTX 3080 Ti / 2080 Ti | `82.0` / `88.0 s` | **`13.2` / `15.7 s`** | **`6.21x` / `5.61x`** | `1.8 GiB` (`sm_86`/`sm_75` CC **`1.0000000`**) |
| **Beta-Gal `InitialModel K=3`** | Full (`100` it) | RTX 3080 Ti / 2080 Ti | `1,079.6` / `1,358.8 s` | **`116.0` / `182.7 s`** | **`9.31x` / `7.44x`** | `10.8 -> 6.4` / `9.7 -> 6.1 GiB` |
| **Beta-Gal `Polish Apply` CPU `--j 24`** | Full (24 movies) | Intel i9-9940X 28T | `430.3 s` | **`28.7 s`** | **`14.99x`** | `10.7 GiB` RSS (CC `0.999991`) |
| **Beta-Gal `Polish Apply` 1-GPU `--gpu`** | Full (24 movies) | RTX 3080 Ti / 2080 Ti | `436.7 s` (CPU) | **`51.2` / `53.3 s`** | **`8.53x` / `8.19x`** | `10.9` / `9.8 GiB` (CC `0.999828`) |
| **8-Job 3D Suite Grand Total** | 8 jobs (incl. `448^3` probe) | RTX 3080 Ti (12G) | `13,299.4 s` | **`3,400.4 s`** | **`3.91x`** | 0 OOMs |
| **8-Job 3D Suite Grand Total** | 8 jobs (incl. `448^3` probe) | RTX 2080 Ti (11G) | `15,027.1 s` | **`6,022.1 s`** | **`2.50x`** | 0 OOMs |

---

## 5. Class2D, InitialModel & Polishing Parameter Sensitivity Sweeps

![Class2D, InitialModel and Polishing Deep Dive](benchmarks/fig3_class2d_initmodel_polishing.png)

### 5A. `Class2D` Parameter Sensitivity (EMPIAR-10028 20k Subset, 2x RTX 4090)

| Sweep Setting | VDAM Stock (200 it) | VDAM Neon (200 it) | VDAM Speedup | EM Stock (5 it) | EM Neon (5 it) | EM Speedup | EM Stack CC | Exact Class Match |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `--tau2_fudge 1` | `341.86 s` | **`47.47 s`** | **`7.20x`** | `333.82 s` | **`101.08 s`** | **`3.30x`** | **`0.999720`** | **`99.93%`** |
| `--tau2_fudge 2` | `359.55 s` | **`49.60 s`** | **`7.25x`** | `332.44 s` | **`100.00 s`** | **`3.32x`** | **`0.999931`** | **`99.73%`** |
| `--tau2_fudge 4` | `371.70 s` | **`52.77 s`** | **`7.04x`** | `327.50 s` | **`99.95 s`** | **`3.28x`** | **`0.999993`** | **`99.88%`** |
| `--strict_highres_exp 12` | `357.61 s` | **`48.19 s`** | **`7.42x`** | `328.53 s` | **`100.54 s`** | **`3.27x`** | **`0.999969`** | **`99.79%`** |
| `--strict_highres_exp 8` | `354.59 s` | **`48.67 s`** | **`7.29x`** | `334.54 s` | **`102.07 s`** | **`3.28x`** | **`0.999974`** | **`99.75%`** |
| `--K 50` (VDAM 200 it) | `275.85 s` | **`35.81 s`** | **`7.70x`** | - | - | - | `2.4 GiB` VRAM | - |
| `--K 200` (VDAM 200 it) | `469.43 s` | **`75.07 s`** | **`6.25x`** | - | - | - | `5.7 GiB` VRAM | - |

### 5B. Bayesian Polishing Parameter Invariance (EMPIAR-10204 Beta-Gal Native `uint16` DEFLATE, 24 Movies)

| Polishing Parameter Variation | Stock CPU (`--j 24`) | Neon CPU (`--j 24`) | Neon GPU (`--gpu 0 --j 8`) | CPU / GPU Speedup | Min CC vs Stock (24 `.mrcs`) |
|---|---:|---:|---:|---:|---|
| Default parameters | `229.94 s` | **`15.33 s`** | **`27.42 s`** | **`15.00x` / `8.39x`** | CPU `0.999990` / GPU `0.999824` |
| Alt motion (`--s_vel 0.8 --s_div 2000 --s_acc 4.0`) | `229.14 s` | **`16.82 s`** | **`38.70 s`** | **`13.62x` / `5.92x`** | CPU `0.999989` / GPU `0.999822` |
| Alt B-factor (`--bfac_minfreq 15 --bfac_maxfreq 4`) | `225.55 s` | **`15.03 s`** | **`27.24 s`** | **`15.01x` / `8.28x`** | CPU `0.999990` / GPU `0.999451` |
| Rescaled box (`--window 256 --scale 128`) | `167.32 s` | **`13.07 s`** | **`23.67 s`** | **`12.80x` / `7.07x`** | CPU `0.999987` / GPU `0.999929` |
| Float32 output (no `--float16`) | `226.17 s` | **`15.20 s`** | **`27.58 s`** | **`14.88x` / `8.20x`** | CPU `0.999990` / GPU `0.999824` |
| Frame subset (`--first_frame 2 --last_frame 20`) | `177.39 s` | **`28.52 s`** | **`25.04 s`** | **`6.22x` / `7.08x`** | Fixes upstream Stock Pass-2 `firstFrame` bug |

---

## 6. Large-Box Scaling (`352^3 / 448^3 / 512^3`, `--pad 2`)

![Large-Box Multi-Tier Scaling](benchmarks/fig4_large_box_scaling.png)

> **Scope Note:** Left panel compares **RELION-5 Neon `v5.0.0` directly against Stock RELION 5.1.1** on tight-VRAM 11-12 GiB GPUs (RTX 3080 Ti and RTX 2080 Ti, zero `--free_gpu_memory`, 0 OOMs). Right panel reports **absolute wall time and peak GPU VRAM** on 2x RTX 4090 up to `512^3 + Blush` (`22.5 GiB` peak VRAM, 0 OOMs; Stock 5.1.1 OOMs or requires manual `--free_gpu_memory` tuning on `448^3`-`512^3` without dynamic allocation). Measured on an anonymized large-box test dataset (timed fixed-iteration runs); will be replaced with resampled public EMPIAR-10028 benchmarks in a future update.

### 6A. Large-Box Speedups Directly vs Stock RELION 5.1.1 (Single Tight-VRAM GPU, 0 OOMs)

| Job (Anonymized Large-Box, 1-GPU) | GPU | Stock 5.1.1 | Neon `v5.0.0` | Speedup vs Stock |
|---|---|---:|---:|---:|
| **`352^3` Local `Refine3D` Std** | RTX 3080 Ti (12G) / RTX 2080 Ti (11G) | `1,437.5` / `2,259.4 s` | **`698.5` / `1,547.0 s`** | **`2.06x` / `1.46x`** |
| **`352^3` Local `Refine3D` + Blush** | RTX 3080 Ti (12G) / RTX 2080 Ti (11G) | `1,281.7` / `1,698.4 s` | **`452.2` / `981.4 s`** | **`2.83x` / `1.73x`** |
| **`352^3` `Class3D` + Blush** | RTX 3080 Ti (12G) / RTX 2080 Ti (11G) | `2,245.9` / `2,531.1 s` | **`853.4` / `1,457.2 s`** | **`2.63x` / `1.74x`** |
| **`448^3` VRAM Probe** | RTX 3080 Ti (12G) / RTX 2080 Ti (11G) | `175.5` / `171.9 s` | **`34.9` / `37.4 s`** | **`5.03x` / `4.60x`** |

### 6B. Absolute Wall Time & Peak VRAM Scaling up to `512^3 + Blush` (2x RTX 4090, `--pad 2`)

| Box Tier / Job (Fixed-Iter Stress Suite) | Neon `v5.0.0` Wall Time | Peak VRAM (24 GiB GPU) | OOMs (Zero `--free_gpu_memory`) |
|---|---:|---:|---:|
| **`352^3`** `Class3D` Align Std / `+Blush` | `474.3` / `599.2 s` | `6.2` / `9.4 GiB` | 0 |
| **`352^3`** `Refine3D` Std / `+Blush` | `689.6` / `494.5 s` | `3.9` / `8.7 GiB` | 0 |
| **`352^3`** `MultiBody` | `88.7 s` | `8.9 GiB` | 0 |
| **`448^3`** `Refine3D` Std / `+Blush` | `1,019.9` / `758.0 s` | `17.4` / `18.0 GiB` | 0 |
| **`448^3`** `MultiBody` | `159.5 s` | `17.4 GiB` | 0 |
| **`512^3`** `Refine3D` Std / `+Blush` | `1,004.1` / `723.2 s` | `17.3` / `22.5 GiB` | 0 |
| **`512^3`** `MultiBody` | `203.4 s` | `17.3 GiB` | 0 |

---

## 7. Complete Preprocessing, Picking, Post-Refinement & Utility Benchmarks (vs Stock 5.1.1)

![Full SPA Pipeline Speedups](benchmarks/fig5_full_spa_pipeline.png)

Both panels in Figure 5 compare strictly identical single-dataset jobs against untouched **Stock RELION 5.1.1** on an explicitly labeled `[Log10 Scale]` axis. The tables below provide the exact underlying **Stock RELION 5.1.1 vs RELION-5 Neon `v5.0.0`** wall times for both **CPU-only** and **opt-in `--gpu`** modes, plus **local NVMe vs shared network storage (NFS)** measurements.

### 7A. Public Datasets: EMPIAR-10028 (`360^3`, 105k) & EMPIAR-10204 (`256^3`, 4.7k / 24 Movies)

| SPA Stage | Dataset & Workstation | Stock 5.1.1 | Neon CPU | Neon `--gpu` | Speedup vs Stock (CPU / GPU) |
|---|---|---:|---:|---:|---|
| **`MotionCorr --use_own`** | Beta-Gal 24 movies (WS-A 4090) | `117.17 s` (CPU) | - | **`15.05 s`** | **`7.79x`** GPU |
| **`MotionCorr --use_own`** | Beta-Gal 24 movies (WS-B 3080 Ti, `-j 6`) | `279.34 s` (CPU) | `260.94 s` | **`25.23 s`** | `1.07x` CPU / **`11.07x`** GPU |
| **`CTFFIND`** (4.1 -> 5.0.2 batch) | Beta-Gal 24 mics (WS-A / WS-B) | `3.53` / `4.84 s` | **`0.62` / `1.19 s`** | *(CPU only)* | **`5.69x` / `4.07x`** CPU (`2.24x` stock 5.0.2) |
| **`Class3D --skip_align` Std** (5 it) | 80S `360^3` (WS-A) / Beta-Gal (WS-A, WS-B) | `217.7` / `53.3` / `118.4 s` | - | **`75.8` / `12.8` / `16.3 s`** | **`2.87x`** / **`4.17x`** / **`7.28x`** GPU |
| **`Class3D --skip_align` + Blush** (5 it) | 80S `360^3` (WS-A) / Beta-Gal (WS-A, WS-B) | `423.6` / `215.3` / `575.6 s` | - | **`110.5` / `31.1` / `53.3 s`** | **`3.83x`** / **`6.92x`** / **`10.80x`** GPU |
| **`CtfRefine`** | 80S `360^3` 105k (WS-A `-j 8` / 4090) | `939.69 s` (CPU) | **`310.95 s`** | **`163.88 s`** | **`3.02x`** CPU / **`5.73x`** GPU |
| **`CtfRefine`** | Beta-Gal `256^3` (WS-A / WS-B `-j 6`) | `32.77` / `61.99 s` | - / **`19.28 s`** | **`6.60` / `12.07 s`** | `3.22x` CPU / **`4.97x` / `5.14x`** GPU |
| **`Reconstruct 3D`** | 80S `360^3` 105k (WS-A `-j 1` stk -> `-j 8`/4090) | `744.66 s` (CPU) | **`202.22 s`** | **`22.31 s`** | **`3.68x`** CPU / **`33.38x`** GPU |
| **`Reconstruct 3D`** | Beta-Gal `256^3` (WS-A / WS-B `-j 6`) | `25.77` / `45.11 s` | - / **`14.83 s`** | **`3.49` / `5.27 s`** | `3.04x` CPU / **`7.38x` / `8.56x`** GPU |
| **`Particle Subtract`** | 80S `360^2` 105k (WS-A `-np 2` -> `-j 8`/4090) | `449.0 s` (CPU) | **`102.8 s`** | **`13.0 s`** | **`4.37x`** CPU / **`34.54x`** GPU |
| **`Particle Subtract`** | Beta-Gal `256^2` (WS-A / WS-B `-j 6`) | `15.00` / `23.11 s` | - / **`6.12 s`** | **`1.27` / `2.23 s`** | `3.78x` CPU / **`11.81x` / `10.36x`** GPU |
| **`MaskCreate`** | 80S `360^3` (WS-A `-j 8` -> 4090) | `32.45 s` (CPU) | - | **`0.47 s`** | **`69.04x`** GPU |
| **`MaskCreate`** | Beta-Gal `256^3` (WS-A / WS-B `-j 6`) | `9.14` / `18.38 s` | - / **`0.44 s`** | **`0.33` / `0.72 s`** | **`41.77x`** CPU / **`27.70x` / `25.53x`** GPU |
| **`PostProcess`** | 80S `360^3` (WS-A) | `9.72 s` (CPU) | - | **`2.10 s`** | **`4.63x`** GPU |
| **`PostProcess`** | Beta-Gal `256^3` (WS-A / WS-B `-j 6`) | `6.08` / `6.79 s` | - / **`1.76 s`** | **`0.96` / `1.80 s`** | **`3.86x`** CPU / **`6.33x` / `3.77x`** GPU |
| **`LocalRes`** | 80S `360^3` (WS-A `-np 4` -> `-j 8`/4090) | `3,242.97 s` (`54m`) | **`143.22 s`** | **`49.59 s`** | **`22.64x`** CPU / **`65.40x`** GPU |
| **`LocalRes`** | Beta-Gal `256^3` (WS-A / WS-B `-j 6`) | `594.26` / `633.65 s` | - / **`25.38 s`** | **`7.07` / `13.65 s`** | **`24.97x`** CPU / **`84.05x` / `46.42x`** GPU |

### 7B. Picking, Extraction, K3 Movies & Core SPA Utilities (NVMe vs Network Storage NFS, Strictly vs Stock 5.1.1)

Measured on Workstation A (`24C/48T`, RTX 4090) comparing identical jobs on local NVMe vs shared network NFS storage against Stock RELION 5.1.1 (or upstream Stock Topaz / pyem):

| Stage / Utility | Test Workload | Speedup (Local NVMe) | Speedup (Network NFS) | Exact Parity / Memory Notes |
|---|---|---:|---:|---|
| **`MotionCorr --use_own --gpu`** | `5760x4092x50` K3 LZW TIFFs (`bin=1` / `bin=2` batch) | **`7.61x`** (`14.7->1.9s`) / **`3.32x`** | **`2.95x`** (`31.0->10.5s`) | `PS CC = 1.000000`, `DW CC >= 0.99993` |
| **`CTFFIND 5.0.2` (batch)** | 12 FP16 K3 mics: PS / thickness / tilt+thickness | **`7.71x`** / **`9.83x`** / **`14.60x`** | **`7.97x`** / - / **`17.30x`** | `0.00 A` DFU/thickness diff (10/12 mics), `0` `/dev/shm` leaks |
| **`AutoPick` LoG (`--j`)** | 12 K3 mics | **`3.53x`** | **`3.54x`** | `1,879 / 1,879` **100.000% bit-exact** (`0.0000 px`, `0.0` FOM) |
| **`AutoPick` GPU Template** | 12 K3 mics (shared-GPU 11 GB cap) | **`1.50x`** | **`1.52x`** | `410 / 410` **100.000% bit-exact**, 0 OOM |
| **`AutoPick` Topaz v0.3.21 daemon** | 12 K3 mics (`34.96s -> 4.52s` NVMe) | **`7.73x`** | **`7.87x`** (`36.6->4.65s`) | `75,031 / 75,031` **bit-exact**; VRAM `10-14 GB -> 1.5-2.0 GB`; zero NFS `proc/` writes |
| **`Extract` (`relion_preprocess`)** | 128 K3 mics / 4,282 pts (`352->128` / `--premultiply_ctf`) | **`5.00x`** CPU / **`8.42x`** GPU | **`5.26x`** CPU | Bit-exact dust removal; atomic `.star` & buffered `.mrcs` |
| **`relion_star_handler`** | `--select` / `--remove_duplicates` / `--compare` | **`2.61x`** / **`3.33x`** / **`59.33x`** | - | SHA-256 byte-exact (`191k` compare in `0.86 s`) |
| **`relion_stack_create`** | Multi-stack assembly | **`1.99x`** | **`10.77x`** | Bit-exact, constant `~16 MiB` RAM |
| **`relion_image_handler`** | Stack filtering / rescaling | **`4.37x`** | **`12.10x`** | `CC = 1.0000000000`, atomic in-place safe |
| **`relion_project`** | 3D projection | **`2.77x`** | **`5.65x`** | `CC = 1.0000000000` |
| **`relion_particle_symmetry_expand`** | Symmetry expansion | **`3.33x`** | - | SHA-256 byte-exact |
| **`relion_csparc2star` (`pyem v0.69`)** | 191k / 300k / 1M particles + passthrough | **`4.21x`** / **`6.05x`** / **`3.62x`** | - | SHA-256 byte-exact, `1.54x-2.24x` lower RAM |

*(Notice how large the network-storage speedups are on I/O-heavy utilities such as `stack_create` `10.8x`, `image_handler` `12.1x`, `project` `5.7x`, and `CTFFIND5` `17.3x` due to buffered sequential I/O and `/dev/shm` staging, while local NVMe isolates pure compute gains cleanly.)*

---

## 8. GPU Saturation Tuning & Gold-Standard Cryo-EM Verification

![GPU Saturation Sweep and Gold-Standard Verification](benchmarks/fig6_tuning_and_gold_standard.png)

1. **Thread / Pool / Streaming Saturation (88-Case Sweep on 2x RTX 4090)**:
   - Optimal setting: `-np 3 --gpu 0:1 --j 8 --pool 64..128` (NVMe streaming, no `--preread_images`), achieving `98-99%` p95 GPU utilization at `59 GiB` RAM.
   - Oversubscribing (`--j 12` or `--j 16`) or using `--pool 256` slows `360^3` iterations by `21-34%`.
2. **Gold-Standard Cryo-EM Verification Summary (100% PASS)**:
   - `_rlnRandomSubset` parity vs reference: **`0` mismatches / `105,247` particles**.
   - Live Half-2 Corruption Canary: Corrupting Half-2 particles yields **`0.0000`** deterministic Half-1 pose diff (`max_abs_diff = 7.45e-9`) vs `3,498.97` Half-2 pose diff.
   - Official Stock 5.1.1 `relion_postprocess` on EMPIAR-10028 80S: **FSC@0.143 = `3.25946 A`**, Guinier B-factor **`-135.63 A^2`**, phase-randomized masked noise-shell FSC mean **`0.000717`**, unmasked noise-shell FSC mean **`0.002563`**.
   - Map & Handedness Parity vs Stock 5.1.1: Beta-Gal D2 CC = **`0.999998`**, 80S masked CC = **`0.997469`**, flipped-hand Z CC = `0.2494` / XYZ CC = `0.1286`.
   - Unit Test Suite (`./bin/tests "[polish][cpu]"`): **`109 / 109`** assertions passing across 6 test cases (full `./bin/tests` suite including `[ctf]`: `110 / 110` assertions in 7 test cases).

---

## 9. Visual 2D Class Average Cross-Validation (Public Datasets)

### EMPIAR-10028 80S Ribosome `Class2D VDAM` (`K=100`, 200 iters, 105k particles)
![EMPIAR-10028 Class2D VDAM Contact Sheet](benchmarks/contact_sheet_80s_class2d_vdam.png)

### EMPIAR-10028 80S Ribosome Converged 25-Iter `Class2D EM` (`K=50`, 10k particles, `7.20 A`)
![EMPIAR-10028 Class2D EM 25-Iter Contact Sheet](benchmarks/contact_sheet_80s_class2d_em25.png)

### EMPIAR-10204 Beta-Galactosidase Cross-Arch `Class2D VDAM` (`sm_86` 12 GiB & `sm_75` 11 GiB)
![EMPIAR-10204 Cross-Arch Class2D VDAM Contact Sheet](benchmarks/contact_sheet_betagal_class2d_xarch.png)
