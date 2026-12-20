# Performance Tuning & HPC Deployment Guide

RELION-5 Neon automatically adapts to GPU architecture, L2 cache size, free VRAM, and host RAM at runtime. Following the guidelines below ensures peak GPU utilization and zero OOMs across workstations and SLURM clusters.

---

## 1. Recommended Job Sizing by Hardware Tier

| Workstation / GPU Tier | `Refine3D` / `Class3D` (MPI) | `Class2D` / `InitialModel` (VDAM, No MPI) | Bayesian Polishing (`relion_motion_refine`) |
|---|---|---|---|
| **High-VRAM 2-GPU** (e.g. 2x RTX 4090 / RTX PRO 4000, 20-24 GiB, 24-48T, 256-512 GiB RAM) | `mpirun -np 3 ... --gpu 0:1 --j 8 --pool 64` (or `100`-`128`, NVMe `--scratch_dir`, **no `--preread_images`**) | `relion_refine --grad --gpu 0,1 --j 8 --pool 100` | **CPU default**: `--j 24` (or `-np 2 --j 8`); **GPU opt-in**: `-np 2 --gpu 0:1 --j 8` |
| **Mid/Tight-VRAM 1-GPU** (e.g. RTX 3080 Ti 12 GiB / RTX 2080 Ti 11 GiB / RTX 5000 16 GiB, 14-28T, 128 GiB RAM) | `mpirun -np 3 ... --gpu 0:0 --j 6 --pool 64` for `Refine3D` (`-np 2 --gpu 0` for `Class3D`, **no `--preread_images`**) | `relion_refine --grad --gpu 0 --j 6 --pool 100` | **CPU default**: `--j 16`-`24`; **GPU opt-in**: `--gpu 0 --j 8` |
| **Low-RAM Workstation** (64 GiB RAM, 4C/8T CPU, 11-16 GiB GPU) | `mpirun -np 3 ... --gpu 0:0 --j 4 --pool 64` for `Refine3D` (`-np 2 --gpu 0` for `Class3D`, NVMe `--scratch_dir`) | `relion_refine --grad --gpu 0 --j 4 --pool 64` | **CPU low-RAM**: `--sbs --j 8` (`~4.6 GiB` peak RSS) |

---

## 2. Streaming vs `--preread_images`

- **Prefer NVMe `--scratch_dir` streaming over `--preread_images`** on large datasets (`> 50k` particles or box `>= 360px`).
- Empirical 88-case sweep results on EMPIAR-10028 (`360^3`, 105k particles, 2x RTX 4090):
  - **Streaming (`--j 8 --pool 64..128`)**: `77.2 s` per 3 global iterations, `59 GiB` host RAM, `98-99%` p95 GPU utilization.
  - **`--preread_images`**: `111.5 s` (`44%` slower) and `150 GiB` host RAM (`2.6x` more RAM).
- **Avoid thread oversubscription**: Setting `--j 12` per MPI follower on `360^3` slows iterations by `5-21%` across 2-GPU workstations (`+4.7%` on 4000 Ada, `+20.4%` on Blackwell, `+20.8%` on 4090) due to OpenMP/CUDA stream contention, and running 2 MPI ranks per GPU (`-np 5 -j 4`) slows runs by `26-39%`. Stick to `--j 6` to `--j 8` per GPU follower.

---

## 3. Multi-GPU MPI vs Single-Process VDAM

- **3D Auto-Refine & 3D Classification (`--pad 2`)**: Use `mpirun -np (N_gpus + 1)` (1 leader + 1 follower per GPU, e.g. `-np 3 --gpu 0:1`).
- **VDAM (`Class2D --grad` & `InitialModel --denovo_3dref --grad`)**: Always run **non-MPI `relion_refine`** with comma-separated GPUs (`--gpu 0,1`). RELION-5 Neon's GPU-resident FP64 VDAM M-step and multi-GPU peer-to-peer projector updates (`RELION_DIRECT_PPREF_MGPU=1`) automatically span all listed GPUs inside a single process.

---

## 4. Bayesian Polishing: CPU vs `--gpu` Guidance

- **Default CPU engine (`RELION_POLISH_CPU_ENGINE=1`)** is fastest on modern many-core CPUs (24C/48T or 14C/28T): `15.4 s` (`14.61x` vs Stock at matched `--j 24`) on 24C Zen 4 and `28.8 s` (`14.63x` at `--j 24` HT / `34.3 s`, `12.25x` at matched `--j 14`) on 14C Skylake-X for 24 native `uint16` DEFLATE movies, with close numerical agreement (`0.999994` mean CC vs Stock). Even on a 4C/8T CPU (`74.5 s` at `--j 8`, `7.20x` vs Stock), it beats 1-GPU polishing because compressed TIFF movie decoding remains CPU-bound.
- **Use `--sbs`** on 64 GiB RAM hosts to cap host RSS to `~4.6 GiB` while retaining strong speedups (`6.2x-11x`).
- **Opt-in `--gpu` polishing** is primarily useful for **multi-GPU MPI** on low-core hosts (`-np 2 --gpu 0:1 --j 4` reached `69.3 s` on a 4C host, edging out 4C CPU) or when offloading CPU compute on shared/throttled workstations (e.g. `--j 8` limited sessions or narrow frame ranges).

---

## 5. SLURM & Shared-Workstation Best Practices

- **Cgroup & CPU Affinity**: RELION-5 Neon's MPI affinity widener (`RELION_BB6_AFFINITY`) and Bayesian Polishing worker pool (`m11_affinity.cpp`) inspect `sched_getaffinity` and live `/proc/meminfo` `MemAvailable`, ensuring co-scheduled SLURM jobs never oversubscribe CPU cores or exhaust system RAM.
- **Shared GPUs**: Because the 3-tier dynamic VRAM allocator coordinates live VRAM usage via PCI-bus shared memory (`GpuPressureShm`), multiple jobs can safely share GPUs without manual `--free_gpu_memory` flags.
- **Shared `/dev/shm` IPC**: Persistent `Blush` and `spIsoNet` daemons use `/dev/shm` for zero-disk-bloat tensor exchange; ensure SLURM jobs leave sufficient `/dev/shm` headroom (`>= 4-8 GiB` per concurrent Blush refinement).
- **Locale Safety**: Export `LC_NUMERIC=C` in SLURM job scripts (and pass `mpirun -x LC_NUMERIC=C`) on non-English systems so STAR floating-point values are never corrupted by comma decimal separators.
- **Mixed-GPU PCI Ordering**: On heterogeneous multi-GPU workstations (e.g. pairing a Quadro RTX 5000 with an RTX 2080 Ti), export `CUDA_DEVICE_ORDER=PCI_BUS_ID` so CUDA device indices (`--gpu 0`, `--gpu 1`) match `nvidia-smi` rather than CUDA's default `FASTEST_FIRST` order.
- **OpenMP Wait Policy on Many-Core MPI Hosts**: On high-core-count multi-rank MPI hosts (e.g. 24-64+ logical CPUs running `mpirun -np 3` or concurrent jobs), export `OMP_WAIT_POLICY=PASSIVE` (and pass `mpirun -x OMP_WAIT_POLICY=PASSIVE`) so GNU `libgomp` puts idle OpenMP worker threads to sleep between barriers rather than busy-spinning, reducing cross-rank contention on non-smooth prime-factor 3D FFT boxes.
