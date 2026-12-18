# Performance Tuning & HPC Deployment Guide

RELION-5 Neon automatically adapts to GPU architecture, L2 cache size, free VRAM, and host RAM at runtime. Following the guidelines below ensures peak GPU utilization and zero OOMs across workstations and SLURM clusters.

---

## 1. Recommended Job Sizing by Hardware Tier

| Workstation / GPU Tier | `Refine3D` / `Class3D` (MPI) | `Class2D` / `InitialModel` (VDAM, No MPI) | Bayesian Polishing (`relion_motion_refine`) |
|---|---|---|---|
| **High-VRAM 2-GPU** (e.g. 2x RTX 4090 / RTX PRO 4000, 20-24 GiB, 24-48T, 256-512 GiB RAM) | `mpirun -np 3 ... --gpu 0:1 --j 8 --pool 64` (or `100`-`128`, NVMe `--scratch_dir`, **no `--preread_images`**) | `relion_refine --grad --gpu 0,1 --j 8 --pool 100` | **CPU default**: `--j 24` (or `-np 2 --j 8`); **GPU opt-in**: `-np 2 --gpu 0:1 --j 8` |
| **Mid/Tight-VRAM 1-GPU** (e.g. RTX 3080 Ti 12 GiB / RTX 2080 Ti 11 GiB / RTX 5000 16 GiB, 14-28T, 128 GiB RAM) | `mpirun -np 2 ... --gpu 0 --j 6 --pool 100` (NVMe `--scratch_dir`, **no `--preread_images`**) | `relion_refine --grad --gpu 0 --j 6 --pool 100` | **CPU default**: `--j 16`-`24`; **GPU opt-in**: `--gpu 0 --j 8` |
| **Low-RAM Workstation** (64 GiB RAM, 8T CPU, 11-16 GiB GPU) | `mpirun -np 2 ... --gpu 0 --j 4 --pool 64` (NVMe `--scratch_dir`) | `relion_refine --grad --gpu 0 --j 4 --pool 64` | **CPU low-RAM**: `--sbs --j 8` (`~4.7 GiB` peak RSS) |

---

## 2. Streaming vs `--preread_images`

- **Prefer NVMe `--scratch_dir` streaming over `--preread_images`** on large datasets (`> 50k` particles or box `>= 360px`).
- Empirical 88-case sweep results on EMPIAR-10028 (`360^3`, 105k particles, 2x RTX 4090):
  - **Streaming (`--j 8 --pool 64..128`)**: `77.2 s` per 3 global iterations, `59 GiB` host RAM, `98-99%` p95 GPU utilization.
  - **`--preread_images`**: `111.5 s` (`44%` slower) and `150 GiB` host RAM (`2.6x` more RAM).
- **Avoid thread oversubscription**: Setting `--j 12` or `--j 16` per MPI follower on `360^3` slows iterations by `21-34%` due to OpenMP/CUDA stream contention. Stick to `--j 6` to `--j 8` per GPU follower.

---

## 3. Multi-GPU MPI vs Single-Process VDAM

- **3D Auto-Refine & 3D Classification (`--pad 2`)**: Use `mpirun -np (N_gpus + 1)` (1 leader + 1 follower per GPU, e.g. `-np 3 --gpu 0:1`).
- **VDAM (`Class2D --grad` & `InitialModel --denovo_3dref --grad`)**: Always run **non-MPI `relion_refine`** with comma-separated GPUs (`--gpu 0,1`). RELION-5 Neon's GPU-resident FP64 VDAM M-step and multi-GPU peer-to-peer projector updates (`RELION_DIRECT_PPREF_MGPU=1`) automatically span all listed GPUs inside a single process.

---

## 4. Bayesian Polishing: CPU vs `--gpu` Guidance

- **Default CPU engine (`RELION_POLISH_CPU_ENGINE=1`)** is fastest on modern high-core-count CPUs (24C/48T or 14C/28T): `15.3 s` (`15.0x` vs Stock) on 24 threads for 24 native `uint16` DEFLATE movies, with bit-exact deterministic output (`0.0` diff).
- **Use `--sbs`** on 64 GiB RAM hosts to cap host RSS to `~4.7 GiB` while retaining `~11x` speedup.
- **Opt-in `--gpu` polishing** is helpful on low-core-count CPUs (4C-8C) where CPU threads are scarce, or when offloading CPU load on shared workstations (`--gpu 0 --j 8` achieves `8.2x-9.3x` vs Stock CPU, and 2-GPU MPI achieves `12.1x`).

---

## 5. SLURM & Shared-Workstation Best Practices

- **Cgroup & CPU Affinity**: RELION-5 Neon's MPI affinity widener (`RELION_BB6_AFFINITY`) and Bayesian Polishing worker pool (`m11_affinity.cpp`) inspect `sched_getaffinity` and live `/proc/meminfo` `MemAvailable`, ensuring co-scheduled SLURM jobs never oversubscribe CPU cores or exhaust system RAM.
- **Shared GPUs**: Because the 3-tier dynamic VRAM allocator coordinates live VRAM usage via PCI-bus shared memory (`GpuPressureShm`), multiple jobs can safely share GPUs without manual `--free_gpu_memory` flags.
- **Shared `/dev/shm` IPC**: Persistent `Blush` and `spIsoNet` daemons use `/dev/shm` for zero-disk-bloat tensor exchange; ensure SLURM jobs leave sufficient `/dev/shm` headroom (`>= 4-8 GiB` per concurrent Blush refinement).
- **Locale Safety**: Export `LC_NUMERIC=C` in SLURM job scripts on non-English systems so STAR floating-point values are never corrupted by comma decimal separators.
