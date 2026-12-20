# Performance Tuning & HPC Deployment Guide

RELION-5 Neon automatically adapts to GPU architecture, L2 cache size, free VRAM, and host RAM at runtime. Following the guidelines below ensures peak GPU utilization and zero OOMs across workstations and SLURM clusters.

---

## 1. Recommended Job Sizing by Hardware Tier

| Workstation / GPU Tier | `Refine3D` / `Class3D` (MPI) | `Class2D` / `InitialModel` (VDAM, No MPI) | Bayesian Polishing (`relion_motion_refine`) |
|---|---|---|---|
| **High-VRAM 2-GPU** (e.g. 2x RTX 4090 / RTX PRO 4000, 20-24 GiB, 24-48T, 256-512 GiB RAM) | `mpirun -np 3 ... --gpu 0:1 --j 8 --pool 64` (or `100`-`128`, NVMe `--scratch_dir` or `--auto_scratch`, **no `--preread_images`**) | `relion_refine --grad --gpu 0 --j 8 --pool 100` (1-GPU fastest for 2D VDAM in `v5.0.3`; use `--gpu 0,1` for 3D `InitialModel`) | **CPU default**: `--j 24`; **2-GPU MPI**: `-np 2 --gpu 0:1 --j 8` (ties 24C Zen 4, beats 12C Zen 4) |
| **Mid/Tight-VRAM 1-GPU** (e.g. RTX 3080 Ti 12 GiB / RTX 2080 Ti 11 GiB / RTX 5000 16 GiB, 14-28T, 128 GiB RAM) | `mpirun -np 3 ... --gpu 0:0 --j 6 --pool 64` for `Refine3D` (`-np 2 --gpu 0` for `Class3D`, **no `--preread_images`**) | `relion_refine --grad --gpu 0 --j 6 --pool 100` | **2-GPU MPI**: `-np 2 --gpu 0:1 --j 6` (`27.2 s` on 14C host); **1-GPU host**: CPU `--j 14`-`24` |
| **Low-RAM Workstation** (64 GiB RAM, 4C/8T CPU, 11-16 GiB GPU) | `mpirun -np 3 ... --gpu 0:0 --j 4 --pool 64` for `Refine3D` (`-np 2 --gpu 0` for `Class3D`, NVMe `--scratch_dir`) | `relion_refine --grad --gpu 0 --j 4 --pool 64` | **2-GPU MPI**: `-np 2 --gpu 0:1 --j 4` (`52.8 s`); **CPU low-RAM**: `--sbs --j 8` (`~4.6 GiB` peak RSS) |

---

## 2. Streaming vs `--preread_images`

- **Prefer NVMe `--scratch_dir` streaming over `--preread_images`** on large datasets (`> 50k` particles or box `>= 360px`).
- Empirical 88-case sweep results on EMPIAR-10028 (`360^3`, 105k particles, 2x RTX 4090):
  - **Streaming (`--j 8 --pool 64..128`)**: `77.2 s` per 3 global iterations, `59 GiB` host RAM, `98-99%` p95 GPU utilization.
  - **`--preread_images`**: `111.5 s` (`44%` slower) and `150 GiB` host RAM (`2.6x` more RAM).
- **High-`--j` thread scaling (`v5.0.3` adaptive GPU scorer cap)**: In `v5.0.0`, setting `--j 12` to `--j 24` per MPI follower on `360^3` slowed iterations by `5-21%` due to OpenMP/CUDA stream contention. Starting in `v5.0.3`, `RELION_REFINE_THR_OPT=1` automatically caps concurrent 3D GPU E-step scorer threads (`RELION_MAX_GPU_SCORERS`) while keeping full `--j` threads for CPU/FFTW/M-step/I/O, so `--j 12` (`33.6 s` on 4090, `42.8 s` on Blackwell) and `--j 24` (`33.7 s` on 4090) now run within `~4%` of `--j 8` (`32.3 s` / `41.6 s`). Still avoid running 2 MPI ranks per GPU (`-np 5 -j 4`), which adds `21-33%` overhead vs `-np 3 -j 8`.
- **Network storage (`--scratch_dir` / opt-in `--auto_scratch`)**: Whenever raw stacks live on shared NFS, use `--scratch_dir /local/nvme` or opt-in `--auto_scratch` (which automatically stages stacks to local NVMe when free space is sufficient and cleans up afterward, cutting `20k 360^3` NFS runtime from `91.5 s -> 55.2 s` at `42%` less RAM than `--preread_images`).

---

## 3. Multi-GPU MPI vs Single-Process VDAM & Opt-In Blush Precision

- **3D Auto-Refine & 3D Classification (`--pad 2`)**: Use `mpirun -np (N_gpus + 1)` (1 leader + 1 follower per GPU, e.g. `-np 3 --gpu 0:1`).
- **VDAM (`Class2D --grad` & `InitialModel --denovo_3dref --grad`)**: Always run **non-MPI `relion_refine`**. For **2D `Class2D VDAM`** on `360^2` boxes in `v5.0.3`, **1-GPU (`--gpu 0`) is now faster than 2-GPU (`--gpu 0,1`)** (`127.2 s` vs `158.3 s` on RTX 4090; `137.8 s` vs `159.2 s` on Blackwell; `159.3 s` vs `167.6 s` on RTX 4000 Ada) because `v5.0.3`'s host-pipeline optimizations made single-GPU mini-batch execution faster than cross-GPU M-step reduction + projector broadcast overhead. For **3D `InitialModel --denovo_3dref --grad`** (heavier compute per mini-batch), multi-GPU `--gpu 0,1` continues to scale cleanly via GPU-resident FP64 VDAM M-step (`RELION_DIRECT_PPREF_MGPU=1`).
- **Opt-In `RELION_BLUSH_PRECISION=auto` (OFF by default)**: Leaves Blush at stock-identical `FP32` unless set. When opted in (`RELION_BLUSH_PRECISION=auto`), `bf16` accelerates `Blackwell sm_120` `Class3D Skip K=8 + Blush` by **`1.31x`** (`231.7 s -> 176.3 s`), whereas on `RTX 4090 sm_89` PyTorch cuDNN `bf16` 3D convolutions currently run ~`15%` slower than default `fp32` (TF32) (`159.8 s -> 183.8 s`). Therefore enable `RELION_BLUSH_PRECISION=auto` primarily on Blackwell/Hopper GPUs (`sm >= 90`) and keep default `fp32` on Ada (`sm_89`).

---

## 4. Bayesian Polishing: CPU vs `--gpu` Guidance

- **2-GPU MPI GPU Polishing (`v5.0.3` async pipelining)**: With `RELION_POLISH_GPU_ASYNC=1` (default ON), exact-FP64 **2-GPU MPI (`mpirun -np 2 ... --gpu 0:1`)** now beats matched-core CPU polishing on **4 of 5 workstations**: `12C Blackwell` (`17.7 s` vs `23.8 s` CPU), `12C Ada` (`20.8 s` vs `24.7 s` CPU), `14C Skylake-X` (`27.2 s` vs `34.3 s` CPU / `28.8 s` HT), and `4C Kaby Lake` (`52.8 s` vs `74.5 s` CPU), and ties `24C Zen 4` (`15.5 s` 2-GPU FP64 vs `15.4 s` 24C CPU; opt-in `RELION_POLISH_GPU_FP32=1` reaches `14.65 s` with `pearson_r = 1.0`).
- **Default CPU engine (`RELION_POLISH_CPU_ENGINE=1`)** remains fastest on single-GPU workstations with >= 12 CPU cores (`15.4 s` on 24C Zen 4, `18.4-18.7 s` with HT on 12C Zen 4, `28.8 s` with HT on 14C Skylake-X, `0.999994` mean CC vs Stock) because compressed TIFF movie decoding is split across all host cores.
- **Use `--sbs`** on 64 GiB RAM hosts when running CPU polishing to cap host RSS to `~4.6 GiB` while retaining strong speedups (`6.2x-11x`).

---

## 5. SLURM & Shared-Workstation Best Practices

- **Cgroup & CPU Affinity**: RELION-5 Neon's MPI affinity widener (`RELION_BB6_AFFINITY`) and Bayesian Polishing worker pool (`m11_affinity.cpp`) inspect `sched_getaffinity` and live `/proc/meminfo` `MemAvailable`, ensuring co-scheduled SLURM jobs never oversubscribe CPU cores or exhaust system RAM.
- **Shared GPUs**: Because the 3-tier dynamic VRAM allocator coordinates live VRAM usage via PCI-bus shared memory (`GpuPressureShm`), multiple jobs can safely share GPUs without manual `--free_gpu_memory` flags.
- **Shared `/dev/shm` IPC**: Persistent `Blush` and `spIsoNet` daemons use `/dev/shm` for zero-disk-bloat tensor exchange; ensure SLURM jobs leave sufficient `/dev/shm` headroom (`>= 4-8 GiB` per concurrent Blush refinement).
- **Locale Safety**: Export `LC_NUMERIC=C` in SLURM job scripts (and pass `mpirun -x LC_NUMERIC=C`) on non-English systems so STAR floating-point values are never corrupted by comma decimal separators.
- **Mixed-GPU PCI Ordering**: On heterogeneous multi-GPU workstations (e.g. pairing a Quadro RTX 5000 with an RTX 2080 Ti), export `CUDA_DEVICE_ORDER=PCI_BUS_ID` so CUDA device indices (`--gpu 0`, `--gpu 1`) match `nvidia-smi` rather than CUDA's default `FASTEST_FIRST` order.
- **OpenMP Wait Policy on Many-Core MPI Hosts**: On high-core-count multi-rank MPI hosts (e.g. 24-64+ logical CPUs running `mpirun -np 3` or concurrent jobs), export `OMP_WAIT_POLICY=PASSIVE` (and pass `mpirun -x OMP_WAIT_POLICY=PASSIVE`) so GNU `libgomp` puts idle OpenMP worker threads to sleep between barriers rather than busy-spinning, reducing cross-rank contention on non-smooth prime-factor 3D FFT boxes.
