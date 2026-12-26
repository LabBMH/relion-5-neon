# RELION-5 Neon

**RELION-5 Neon (`v5.1.0`)** is a performance-optimized fork of **RELION 5.1.1** (`3dem/relion` `ver5.1` @ `e7823d26`) providing complete GPU and CPU acceleration across **single-particle analysis (SPA)**, **helical reconstruction**, **cryo-electron tomography / subtomogram averaging (Cryo-ET / STA)**, and **across-the-board CPU-only systems** (`-DCUDA=OFF` or omitting `--gpu`) on NVIDIA workstations (`sm_75` Turing, `sm_86` Ampere, `sm_89` Ada Lovelace, `sm_120` Blackwell) and multi-core x86-64 CPUs (3-tier runtime **AVX-512 / AVX2+FMA / scalar** dispatch with zero global `-mavx*` flags), plus license-clean out-of-process **Warp / WarpTools** integration. It targets the same algorithms and Gold-Standard half-set separation as Stock RELION 5.1.1 and reproduces matching results across 8 public EMPIAR datasets (with TF32 used only for coarse pre-scoring followed by FP32 rescoring, FP64 precision in M-step and utility GPU engines, and opt-out bug fixes for upstream Stock cryo-ET, helical, and Multi-Body math bugs).

**Quick Links:** [SPA User Guide](docs/SPA_USER_GUIDE.md) | [Helical User Guide](docs/HELICAL_USER_GUIDE.md) | [Cryo-ET / STA User Guide](docs/STA_USER_GUIDE.md) | [Benchmarks (18 Figures)](docs/BENCHMARKS.md) | [Build & Install](docs/BUILD_AND_INSTALL.md) | [NFS / SLURM Cache](docs/STORAGE_AND_SLURM_CACHE.md) | [Zenodo Archive v8 (`10.5281/zenodo.25616100`, Concept `10.5281/zenodo.25421024`)](https://doi.org/10.5281/zenodo.25616100)

---

## Scope & Validation Status

| Workflow | Status (`v5.1.0`) | Validation Scope & User Notes |
|---|---|---|
| **Single-Particle Analysis (SPA) + Out-of-Process Warp** | **Validated on public SPA benchmarks** (`v5.0.0-v5.1.0`) | Full SPA coverage across 5 workstations, 10 GPUs, 4 NVIDIA generations, and 4 CPU generations (`EMPIAR-10028`, `10204`, `10180`). `v5.1.0` completes a whole-codebase dual-model audit fixing **120 confirmed defects** (`49` Neon + `71` inherited Stock 5.1.1 bugs, including all `6` critical `S0` upstream crash/corruption bugs and `STOCK-S1-05` Multi-Body subtraction) and adds **18 high-ROI performance engines**, including MPI `MotionCorr` async overlap (`22.46x` vs Stock), Multi-Body per-body GPU batching (`RELION_MULTIBODY_BATCH`), single-set `InitialModel` VDAM GPU M-step (`10.21x`), combined `CtfRefine --fit_defocus --fit_bfacs --gpu` (`10.04x`, `0.000 A` diff), native GPU `Class3D --skip_rotate` (`8.82x`, `CC=1.0`), POSIX `/dev/shm` IPC, and `src/neon_env_registry.h`. |
| **Helical Reconstruction (GPU + CPU)** | **Accelerated & validated in `v5.0.9-v5.1.0`** | Full GPU + CPU helical engine (`cuda_helix.cu`, `--helix --gpu` extraction, `relion_helix_toolbox --j/--gpu` upgraded in `v5.1.0` to single-upload GPU search [`11.88x` `--search`, `5.95x` `--impose` on EMPIAR-10020 `260^3` TMV], unlocked helical `Class2D` EM/VDAM, `Class3D`, `Refine3D`, `v5.1.0` 3D helical VDAM GPU M-step incl. `--helical_symmetry_search`, `helix_inimodel2d`, 5 upstream helical fixes with `RELION_HELIX_STOCK_BUG_COMPAT=1`, and `relion_particle_symmetry_expand --helix` `z=0` retention). Validated on **EMPIAR-10020** TMV (`8.57x` converged `Refine3D`, seeded dual-Stock `4.65 A`/`4.57 A`, `CC=0.999583`), **EMPIAR-10230** Tau AD (`13.1x` extract, `5.19x` VDAM, `18.5x` less VRAM), and **EMPIAR-10019** VipA/VipB. |
| **Cryo-ET / STA (GPU + CPU)** | **Accelerated & hardened (`v5.0.5-v5.1.0`)** | Full STA GPU (`5.45x-54.6x` across all 5 Jaz `--gpu` utilities, `v5.0.13` native Mode A GPU `Class3D --skip_align` `5.74x-8.13x` vs Stock resolving Issue `#6`, and `v5.1.0` Ozaki Tensor-Core FP64 GEMM for dense `tomo_align --motion` [`54.56x` vs archived Stock], GPU `tomo_reconstruct_tomogram` `9.19x`, streaming `tomo_bin_stack` [`2.61x` lower RSS, `1.46x` faster, bit-exact], and single-slice `tomo_catalogue_tomos` [`17.76x` lower RSS, `6.55x` faster, bit-exact]) and CPU-only (`-DCUDA=OFF`: `3.08x` `refine_ctf`, `1.82x` `reconstruct_particle` `CC=1.0`, `2.19x` Mode A `--skip_align`), validated on **EMPIAR-10164** (`C6`) & **EMPIAR-10045** (`C1`) with `RELION_TOMO_*=0\|1\|2` self-checks. |
| **Across-the-Board CPU-Only Engine (`-DCUDA=OFF` / No `--gpu`)** | **Accelerated & validated in `v5.0.9-v5.1.0`** | 3-tier runtime **AVX-512 / AVX2+FMA / scalar** engine across ALL `relion_refine` modes (`1.9x-12.5x` speedups, `17.5x` 24-core scaling), extended in `v5.1.0` with SIMD `projectActiveFused3D` (`3.15x` vs Stock / `1.49x` vs scalar on `-DCUDA=OFF` aligned `Class3D`, `CC=1.0`, `4.1x-4.5x` AVX-512 & `3.78x` AVX2 microkernel speedup with cross-compiler `fp-contract=off`), `relion_reconstruct` (`4.0x`), `PostProcess`, `AutoPick`, `LocalSym`, Helical CPU, and STA CPU. Audited for `0` leaked `%zmm`/`%ymm` symbols and verified live on AVX2-only Core i7-7700K (`0 SIGILL`). |

> **GUI & Stock Interop:** Audited FLTK GUI for both SPA and `relion --tomo` (`Neon` tabs, `LC_NUMERIC=C`, live completion/abort polling, slow-storage NVMe cache controls) with all **`45/45` (`22/22` SPA + `23/23` Tomo-mode)** active GUI default `job.star` files opening with 0 warnings in untouched Stock RELION 5.1.1 on both GPU and CPU builds, **`16/16`** CTest suites (`137` Catch2 test cases [`123` CPU + `14` GPU], MPI & bad-SHM MPI, plus 12 end-to-end CLI regressions; `13` CPU/MPI/CLI suites and **`68/68`** Python unit tests run in GitHub Actions CI on x86-64 and aarch64), **`11/11`** build/sanitizer variants PASS (`CUDA=ON/OFF`, `ALTCPU=ON`, `DoublePrec_CPU=OFF`, `DoublePrec_ACC=ON`, `CachedAlloc=OFF + CustomAllocMemGuards=ON + BUILD_PPS_EXP=ON`, `LC_ALL=sv_SE.UTF-8`, and Host `ASan+UBSan` with `0` errors across `448,414` assertions), `0` `compute-sanitizer` (`memcheck --leak-check full`, `racecheck`, `synccheck`) errors/leaks/hazards across all 4 NVIDIA architectures, and **`0`** Neon GPU OOMs across the test matrix.
>
> **Maintainer & Attribution:** Maintained by **Ole Unseld** (`ole.unseld@ki.se`, LabBMH) and developed/audited using **Google Antigravity (`agy`) / Gemini Neon**. Built on [`3dem/relion`](https://github.com/3dem/relion) (`ver5.1`, GPL-2.0-or-later) with major optimizations adapted from [`genisvalentin/relion`](https://github.com/genisvalentin/relion) (`relion-opt-v16`, `feature/cpu-polishing` & PR #2, GPL-2.0-or-later) and [`moritztng/tt-cryo`](https://github.com/moritztng/tt-cryo) (GPL-2.0-or-later).

![RELION-5 Neon SPA Benchmark Summary](docs/benchmarks/fig1_headline_speedups.png)

---

## What Changes for Users? (Start Here)

- **For Single-Particle Analysis -> [`docs/SPA_USER_GUIDE.md`](docs/SPA_USER_GUIDE.md)**:
  - **Default ON**: Grow-on-demand dynamic VRAM slab allocator with lock-optimized O(1) 48-bucket segregated free lists (`RELION_ALLOC_OPT=1` in `v5.0.11`, `1.48x-2.48x` `Class2D EM` multi-thread scaling across `sm_75`/`86`/`89`/`120`, no startup pre-allocation or `--free_gpu_memory` tuning needed, `0` OOMs up to `512^3 + Blush`), compact 3D device back-projectors (now also active in `--skip_align` and 3D VDAM), compact Multi-Body host masks + pipelined Multi-Body M-step (`9.97x` vs Stock), batched 2D/3D GPU E/M engines, runtime **AVX-512 / AVX2+FMA** CPU-only `Class3D --skip_align` (`12.45x` full SPA engine, `1.35x-1.41x` `--ini_high 6`, `2.19x` STA Mode A, `CC = 1.0`), multi-core CPU Bayesian Polishing, persistent `/dev/shm` Blush & Topaz daemons, and persistent local NVMe caching for NFS/NAS (`RELION_LOCAL_CACHE_DIR`).
  - **Opt-in `--gpu` & `--j` flags**: Opt-in `--gpu` added to `MotionCorr (--use_own)` (`15.3x` dual-stream GPU pipeline), `Extract`, `CtfRefine` (`2.25 s` regularized FP64), `Polish`, `Subtract` (`70.2x` 3-stream 2-GPU), `Reconstruct` / `ExternalReconstruct` (100% GPU Z-slab FP64 backprojection down to `11 GiB`), `MaskCreate`, `PostProcess` (plus opt-in `--auto_mask` saving `postprocess_automask.mrc`), and `LocalRes` (`115.3x` batched pruned-FFT GPU); `--j` threading added across preprocessing and post-processing utilities; opt-in algorithmic extensions (`--per_particle_scale`, `--dynamic_automask` saving `run_dynamic_mask.mrc`, `--focused_mask`, `--reg_defocus_sigma`, `--class3d_early_stop_*`, `--auto_scratch`).
  - **Out-of-process Warp / WarpTools integration (`v5.0.8`, `relion_warp` + FLTK GUI)**: Isolated GPL-3.0 Warp environment (`--tools warp`) emitting full RELION-5 `data_optics` STARs in standard job folders (`MotionCorr`, `CtfFind`, `AutoPick`, `Extract`, `Select`, and `Neon -> Warp Tools` menu). Supports single-round movie preprocessing (`Motion + CTF + Dual BoxNet3/BoxNet2 multi-setting sweeps + Movie Extract` in 1 pass, `43.87 s` on 24 K2 movies), soft-feathered contaminant-masked CTF for both Warp CTF (`50x` error reduction) and CTFFIND 5.0.2 (`123x` error reduction on gold/Bragg contamination), universal contaminant `mask-filter` for LoG/Topaz/Template/BoxNet, true movie-level extraction (`3.154 A`, `-20.76 A^2` B-factor vs `-40.05 A^2` micrograph extraction), and direct Warp to RELION Bayesian Polishing (`3.124 A`, `-13.78 A^2` B-factor, masked `CC = 0.9441`).
- **For Helical Reconstruction -> [`docs/HELICAL_USER_GUIDE.md`](docs/HELICAL_USER_GUIDE.md)** (`v5.0.9-v5.1.0`):
  - **Default ON**: Unlocked helical `Class2D` EM & VDAM (`4.45x-5.19x`, `18.5x` lower VRAM), helical `Class3D` & `Refine3D --helical_symmetry_search` (`8.57x` converged TMV, `6.37x-6.43x` seeded `4.57-4.65 A`, `CC=0.999583`), `v5.1.0` 3D helical VDAM GPU M-step (including `--helical_symmetry_search`), FP64 GPU/OpenMP CPU helical masking & symmetry search, zero-alloc helical prior selection, lock-free `relion_helix_inimodel2d` (`3.00x`), 5 upstream helical bug fixes (`RELION_HELIX_STOCK_BUG_COMPAT=0|1`), and `relion_particle_symmetry_expand --helix` `z=0` original-particle retention.
  - **Opt-in `--gpu` / `--j`**: `relion_preprocess --helix --gpu` (`10.2x-13.1x`), `relion_autopick --LoG --gpu` (`13.1x-24.2x`), and `relion_helix_toolbox --j` / `--gpu` (`5.95x-6.36x` `--impose`, `10.70x-11.88x` single-upload `--search` on EMPIAR-10020 `260^3` TMV in `v5.1.0`).
- **For CPU-Only Systems (`-DCUDA=OFF` or No `--gpu`)** (`v5.0.9-v5.1.0`):
  - **Default ON**: 3-tier runtime **AVX-512 / AVX2+FMA / scalar** dispatch across ALL `relion_refine[_mpi]` modes (extended in `v5.1.0` with SIMD `projectActiveFused3D` delivering `3.15x` vs Stock / `1.49x` vs scalar on `-DCUDA=OFF` aligned `Class3D` with `CC=1.0`; `12.45x` `Class3D --skip_align`, `7.74x` `InitialModel` 3D VDAM, `7.34x` `Class3D` aligned, `5.02x-5.45x` `Refine3D`, `2.54x-3.47x` `Class2D`), `relion_reconstruct` (`3.99x`, `CC=1.0`), `PostProcess` (`1.47x`), `AutoPick`, `LocalSym`, Helical CPU, and Cryo-ET/STA CPU (`3.08x` `refine_ctf`, `1.82x` `reconstruct_particle`).
- **For Cryo-ET / Subtomogram Averaging -> [`docs/STA_USER_GUIDE.md`](docs/STA_USER_GUIDE.md)**:
  - **Default ON**: Mode A (2D tilt-series stacks) & Mode B (3D pseudo-subtomograms) `relion_refine[_mpi]` GPU & I/O engines (including GPU FP64 `tomo_sum_ctf2`, fused Mode A coarse scoring, and `v5.0.13` native CUDA GPU `Class3D --skip_align` for Mode A [`RELION_TOMO_SKIP_ALIGN_GPU=0|1|2`, `5.74x-8.13x` vs Stock, `minCC = 0.99990-0.99999`]), runtime **AVX-512 / AVX2+FMA** CPU-only `Class3D --skip_align` (`2.19x` Mode A, `1.30x` Mode B, `CC = 1.0`, zero idle GPU context on CPU fallback), `2.09x` faster CPU Mode B `subtomo`, LPT + dynamic SHM MPI work-stealing, multi-GPU CryoCARE prediction sharding, and fixes for 6 upstream Stock 5.1.1 Category B cryo-ET math bugs (with `RELION_TOMO_STOCK_BUG_COMPAT=1` escape hatch).
  - **Opt-in `--gpu` flags**: 2nd-generation CUDA engines across all 5 Jaz STA binaries (`reconstruct_tomogram` `20.4x` GPU WBP + resample, `subtomo` up to `64.9x`, `reconstruct_particle` `11.3x` plane-slab + 2D-LUT + async backup, `refine_ctf` `25.3x` VRAM slice cache, and `align/polish` `54.56x` Ozaki FP64 / zero-spill Phase B) plus shared `MotionCorr`, `MaskCreate`, `PostProcess`, and `LocalRes`, exposed in `relion --tomo`.

---

## Summary Benchmarks (Public EMPIAR Datasets)

Measured on **`2x RTX 4090 + 24C CPU`** vs untouched Stock RELION 5.1.1 (Blush at stock `FP32`). Real-world speedups vary with dataset size, box size, GPU tier, CPU cores, and storage; see [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) for all **5 workstations / 6 GPU tiers / 4 NVIDIA generations**, all **25 SPA stages**, all **18 figures** (including [`fig15_v509_helical_pipeline.png`](docs/benchmarks/fig15_v509_helical_pipeline.png), [`fig16_v509_cpu_only_simd_scaling.png`](docs/benchmarks/fig16_v509_cpu_only_simd_scaling.png), [`fig17_v509_wave5_gpu_coverage.png`](docs/benchmarks/fig17_v509_wave5_gpu_coverage.png), and [`fig18_v510_engines_and_parity.png`](docs/benchmarks/fig18_v510_engines_and_parity.png)), and Gold-Standard parity checks (`3.25946 A` 80S SPA, `4.57-4.65 A` EMPIAR-10020 TMV helical, `3.32308 A` EMPIAR-10164 STA, Half-2 corruption canaries, and `> 6.0 A` null controls).

### Single-Particle Analysis (SPA)

| Core SPA Job | Public Dataset | Stock 5.1.1 | Neon `v5.0.7-v5.1.0` | Speedup | Parity / Memory Note |
|---|---|---:|---:|---:|---|
| **`MotionCorr --use_own --gpu`** | EMPIAR-10204 Beta-Gal (24 mov) | `93.9 s` | **`6.12 s`** (2-GPU) | **`15.34x`** | `2.34x` vs `v5.0.3`; dual-stream pinned pipeline (`6.39 s` 1-GPU) |
| **`Class2D VDAM` (`K=100`, 200 it)** | EMPIAR-10028 80S (105k) | `25.0 m` | **`1.8 m`** (`109.7 s`, 2-GPU) | **`13.66x`** | 1-GPU `119.3 s` / 2-GPU `109.7 s`; ACS-safe P2P broadcast |
| **`InitialModel K=3` (1-GPU, 200 it)** | EMPIAR-10028 / 10204 | `59.3 m` | **`6.1 m`** | **`9.65x`**\* | Branch-matched: `5.4x-8.3x` 80S; `9.1x-16.3x` Beta-Gal |
| **`Refine3D` Std / + Blush (FP32)** | EMPIAR-10028 80S (105k) | `134.5` / `329.3 m` | **`13.3`** / **`21.4 m`** | **`10.10x`** / **`15.37x`** | `v5.1.0` full convergence (`799.4 s` / `1,285.5 s`); exact `3.259 A` / `3.216 A` Stock PP (`0 / 105,247` swaps) |
| **`Multi-Body` (2-Body `360^3`, 5 it)** | EMPIAR-10028 80S | `28.3 m` | **`2.8 m`** (`170.4 s`) | **`9.97x`** | **`1.78x-2.36x`** vs `v5.0.4` across 4 hosts; exact `3.627 A` / `3.859 A` |
| **`Class3D --skip_align` (CPU-Only)** | EMPIAR-10028 80S (`10k K=4`) | `173.4 s` (full) / `39.4 s` (`--ini_high 6`) | **`13.9 s`** / **`27.9 s`** (AVX-512) | **`12.45x`** / **`1.41x`** | Full `v5.0.9` CPU engine `12.45x` (`173.4 -> 13.9 s`); `v5.0.7` `--ini_high 6` `1.41x` (`CC = 1.000000000000`) |
| **`Reconstruct --pad 3` (`1083^3` FP64)** | EMPIAR-10028 80S | `724.6 s` (`v5.0.2`) | **`36.0 s`** | **`20.13x`** | `11-16 GiB` 100% GPU Z-slab **`2.42x-4.26x`** vs `v5.0.4` (`25.4-28.5 s`) |
| **`Subtract --gpu` / `LocalRes --gpu`** | EMPIAR-10028 80S (`360^3`) | `7.5 m` / `54.0 m` | **`6.40 s`** / **`28.1 s`** | **`70.2x`** / **`115.3x`** | **`2.03x`** / **`1.76x`** faster than `v5.0.3` |
| **`Polish Apply` (CPU / 2-GPU MPI)** | EMPIAR-10204 Beta-Gal | `225.6 s` | **`15.4`** / **`13.7 s`** | **`14.61x`** / **`16.50x`** | 2-GPU FP64 beats matched CPU on all 5 hosts; `CC = 0.999994` |

*\*80S `InitialModel K=3` shows a bimodal bifurcation after iter ~85 in both Stock and Neon; branch-matched speedups are `5.40x-8.25x` on 80S and `9.1x-16.3x` on Beta-Gal (see [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)). In `v5.0.11`, `RELION_ALLOC_OPT=1` adds a further `1.48x-2.48x` `Class2D EM` multi-thread scaling speedup across `sm_75`/`86`/`89`/`120` with exact `0.000 A` Gold-Standard parity (`2.924 A` EMPIAR-10204, `2.680 A` EMPIAR-10028).*

### Cryo-ET / Subtomogram Averaging (STA, `v5.0.5-v5.1.0`)

| Core Cryo-ET / STA Job | Public Dataset | Stock 5.1.1 | Neon `v5.0.7-v5.1.0` | Speedup | Parity / Notes |
|---|---|---:|---:|---:|---|
| **`ReconstructTomogram --gpu` (WBP, 5 split)** | EMPIAR-10164 | `146.0 s` | **`7.16 s`** | **`20.39x`** | **`5.45x`** vs `v5.0.5` (`39.0 s`), `CC = 1.0000000` |
| **`Subtomo --stack2d --gpu` (30.6k) / 3D CPU** | EMPIAR-10164 | `27.4 m` / `15.1 s` | **`38.3 s`** / **`7.26 s`** | **`42.9x`** / **`2.09x`** | Mode B 3D CPU `2.09x` faster; `13.2x-64.9x` 2-GPU across 5 hosts |
| **`Class3D --skip_align` (Mode A GPU, `v5.0.13`)** | EMPIAR-10164 (`192^3 K=6` / `128^3 K=4`) | `245.0 s` / `144.5 s` | **`30.1 s`** / **`24.2 s`** (2-GPU) | **`8.13x`** / **`5.96x`** | 1-GPU `6.91x`/`5.74x`; `minCC = 0.99990-0.99999` vs Stock; `=2` self-check PASS |
| **`Class3D --skip_align` (CPU-Only Mode A)** | EMPIAR-10164 (`6k K=6`) | `24.0 s` | **`11.0 s`** (AVX-512) | **`2.19x`** | AVX2 `11.2 s` (`2.14x`); Mode B 3D `1.30x`; `CC = 1.000000000000` |
| **`Refine3D` Mode A (bin-1 `192px` / bin-6 `30.6k`)** | EMPIAR-10164 | `265 s` / `28.5 m` | **`27.3 s`** / **`5.7 m`** | **`9.72x`** / **`5.01x`** | + GPU FP64 `tomo_sum_ctf2` & fused Mode A coarse diff2 in `v5.0.7` |
| **`ReconstructParticle --gpu` (`b=512 C6`, `job025`/`job078`)** | EMPIAR-10164 | `439.7` / `433.3 s` | **`38.8`** / **`38.5 s`** | **`11.34x`** / **`11.27x`** | **`1.40x-1.43x`** vs `v5.0.5`; exact `3.98769 A` / `3.32308 A`, `CC = 1.0000` |
| **`CtfRefine --gpu` (`b=512`, full)** | EMPIAR-10164 | `13.3 m` | **`31.5 s`** | **`25.35x`** | **`3.14x`** vs `v5.0.5` (`99.0 s`); VRAM slice cache + reg opt |
| **`Align / Polish --gpu` (`b=512`, 5 tomos)** | EMPIAR-10164 | `157.7 m` | **`2.9 m`** (`173.4 s` `v5.1.0` Ozaki) | **`54.56x`** | **`1.05x`** vs `v5.0.13` (`181.4 s`), **`54.56x`** vs Stock; `367,518` shift rows |
| **`LocalRes --gpu` (`192px`)** | EMPIAR-10164 | `304.1 s` | **`2.51 s`** | **`121.2x`** | `CC = 1.0000000`, `max_abs_diff = 0.0` |

<details>
<summary><b>Click to expand: v5.0.9 Helical Pipeline, Across-the-Board CPU-Only SIMD & Wave 5 GPU Coverage Figures (<code>fig15</code>, <code>fig16</code>, <code>fig17</code>)</b></summary>

![RELION-5 Neon v5.0.9 Complete Helical Pipeline and Stock 5.1.1 Parity](docs/benchmarks/fig15_v509_helical_pipeline.png)

![RELION-5 Neon v5.0.9 Across-the-Board CPU-Only Engine, 3-Tier SIMD and Core Scaling](docs/benchmarks/fig16_v509_cpu_only_simd_scaling.png)

![RELION-5 Neon v5.0.9 Wave 5 GPU Coverage Unlocks and Verification Gate](docs/benchmarks/fig17_v509_wave5_gpu_coverage.png)

</details>

<details>
<summary><b>Click to expand: v5.0.8 Out-of-Process Warp Integration, Masked CTF & Direct Polishing Figure (<code>fig14_v508_warp_integration.png</code>)</b></summary>

![RELION-5 Neon v5.0.8 Warp Integration, Masked CTF and Direct Polishing](docs/benchmarks/fig14_v508_warp_integration.png)

</details>

<details>
<summary><b>Click to expand: v5.0.7 Multi-Workstation Gains, CPU SIMD & Stock Parity Figure (<code>fig13_v507_perf_and_parity.png</code>)</b></summary>

![RELION-5 Neon v5.0.7 Release Gains, CPU SIMD and Stock 5.1.1 Parity](docs/benchmarks/fig13_v507_perf_and_parity.png)

</details>

<details>
<summary><b>Click to expand: Cryo-ET / STA Pipeline Figure (<code>fig11_v505_sta_pipeline.png</code>)</b></summary>

![RELION-5 Neon v5.0.5 Cryo-ET STA Pipeline Speedups](docs/benchmarks/fig11_v505_sta_pipeline.png)

</details>

---

## Quick Install & Validation

See [`docs/BUILD_AND_INSTALL.md`](docs/BUILD_AND_INSTALL.md) for Linux prerequisite commands (`apt` / `dnf`, CUDA 12.4+), multi-arch cluster builds (`--cuda-arch "75;86;89;120"`), and validation steps. Both commands below check prerequisites upfront, auto-detect GPUs, compile with `-O3 -march=native` (and `Ninja` if available), run all Catch2 tests, and run the SPA + STA smoke test:

```bash
# Core RELION-5 Neon only (SPA + Cryo-ET/STA + relion_neon_diag)
git clone https://github.com/LabBMH/relion-5-neon.git && cd relion-5-neon && ./scripts/install_relion_neon.sh

# Core RELION-5 Neon + all out-of-process companion tools (Blush daemon, CTFFIND 5.0.2, Topaz, pyem, SideSplitter GPU, spIsoNet, RECOVAR, Warp / WarpTools)
git clone https://github.com/LabBMH/relion-5-neon.git && cd relion-5-neon && ./scripts/install_relion_neon.sh --with-tools
```

<details>
<summary><b>Click to expand: Manual CMake Multi-Arch Build Commands</b></summary>

```bash
git clone https://github.com/LabBMH/relion-5-neon.git
cd relion-5-neon && mkdir build && cd build

# Unified multi-architecture CUDA build (add 120 for Blackwell with CUDA 12.8+)
cmake .. \
  -DCUDA=ON -DCUDA_ARCH="75;86;89" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_FLAGS_RELEASE="-O3 -DNDEBUG -march=native" \
  -DCMAKE_CXX_FLAGS_RELEASE="-O3 -DNDEBUG -march=native" \
  -DBUILD_TESTS=ON

make -j$(nproc)
ctest --output-on-failure                # Full CTest suite (CPU/GPU Catch2, MPI, and CLI regressions)
../neon_tools/verify_relion_neon.sh      # Optional fast GPU/MPI/SPA+STA node smoke test
```

</details>

---

## Documentation Map & Branches

### User Guides
- [**SPA User Guide**](docs/SPA_USER_GUIDE.md): Job-by-job SPA flags (`--gpu`, `--j`, opt-in algorithms), CPU-only SIMD, GUI tabs, CLI recipes, companion tools, and self-checks.
- [**Helical User Guide**](docs/HELICAL_USER_GUIDE.md): Complete `v5.0.9-v5.1.0` helical GPU + CPU reference (`--helix`, `helix_toolbox`, `helix_inimodel2d`, `RELION_HELIX_*=0|1|2`, `RELION_HELIX_STOCK_BUG_COMPAT`).
- [**Cryo-ET / STA User Guide**](docs/STA_USER_GUIDE.md): Job-by-job STA flags (5 Jaz `--gpu` utilities, CPU-only STA, CryoCARE multi-GPU, Mode A/B `relion_refine`), Tomo GUI, 6 upstream Stock bug fixes, and validation checklist.
- [**Opt-In Algorithmic Extensions**](docs/OPT_IN_ALGORITHMS.md): Formulations and EMPIAR-10028 validation for `--per_particle_scale`, `--reg_defocus_sigma`, `--dynamic_automask`, `--focused_mask`, and `--class3d_early_stop_*`.

### Installation, Storage & Tuning
- [**Build & Installation Guide**](docs/BUILD_AND_INSTALL.md): Multi-arch CUDA compilation, `neon_tools/` recipes, and smoke tests.
- [**Slow-Storage (NFS / NAS) & SLURM Cache Guide**](docs/STORAGE_AND_SLURM_CACHE.md): Persistent source-mirrored NVMe cache (`RELION_LOCAL_CACHE_DIR`), async checkpoints, stage-out, and SLURM prolog/epilog design.
- [**Performance Tuning & HPC Guide**](docs/PERFORMANCE_TUNING.md): Recommended `--j`, `--pool`, multi-GPU MPI vs single-process VDAM threading, and SLURM cgroup/affinity settings.

### Engineering, Benchmarks & Provenance
- [**Benchmarks & Gold-Standard Verification**](docs/BENCHMARKS.md): Complete 25-stage SPA + Helical + CPU-Only + 5-workstation STA + Warp integration benchmark report, all 18 figures, Gold-Standard canaries, and [`version_history.json`](docs/benchmarks/version_history.json).
- [**Technical Overview**](docs/TECHNICAL_OVERVIEW.md): Subsystem-by-subsystem internals and the full `RELION_*=0|1|2` toggle reference.
- [**Real-World Issues, Fixes & Roadmap**](docs/ISSUES_AND_BOTTLENECKS.md): Bugs fixed across 5 workstations (incl. 120 `v5.1.0` audit fixes) and remaining `v5.2.0+` roadmap items.
- [**Attribution & Licensing**](ATTRIBUTION.md) | [**Changelog**](CHANGELOG.md) | [**Contributing**](CONTRIBUTING.md)

**Branches:** `main` (validated release) | `dev` (active integration) | `upstream-ver5.1` (untouched `3dem/relion` `e7823d26` baseline for `git diff upstream-ver5.1..main -- src/`).

---

## Citations & Licensing

RELION-5 Neon core executables are licensed under **GPL-2.0-or-later** ([`LICENSE`](LICENSE) / [`COPYING`](COPYING)), matching upstream `3dem/relion` and preserving all upstream author credits ([`AUTHORS`](AUTHORS)). Companion recipes under `neon_tools/` retain their verbatim upstream licenses ([`neon_tools/README.md`](neon_tools/README.md)).

If you use **RELION-5 Neon** in your research, please cite upstream **RELION** and every original tool or method used in your workflow (complete DOIs in [`ATTRIBUTION.md`](ATTRIBUTION.md) and [`CITATION.cff`](CITATION.cff)).

<details>
<summary><b>Click to expand: Full Tool, Method, Dataset Citations & Prior-Art Notice</b></summary>

- **RELION Core & Methods** (`3dem/relion`): [Scheres (2012)](https://doi.org/10.1016/j.jsb.2012.09.006); [Chen et al. (2013)](https://doi.org/10.1016/j.ultramic.2013.06.004); [Bai et al. (2015)](https://doi.org/10.7554/eLife.11182); [Kimanius et al. (2016)](https://doi.org/10.7554/eLife.18722); [Zivanov et al. (2018)](https://doi.org/10.7554/eLife.42166); [Nakane et al. (2018)](https://doi.org/10.7554/eLife.36861); [Zivanov et al. (2019)](https://doi.org/10.1107/S205225251801463X); [Zivanov et al. (2020)](https://doi.org/10.1107/S2052252520000081); [Kimanius et al. (2021)](https://doi.org/10.1042/BCJ20210708); [Burt et al. (2024)](https://doi.org/10.1002/2211-5463.13873).
- **Companion Tools**: **Warp / WarpTools & BoxNet** ([Tegunov & Cramer, 2019](https://doi.org/10.1038/s41592-019-0580-y)); **Blush** ([Kimanius et al., 2024](https://doi.org/10.1038/s41592-024-02304-8)); **CTFFIND5/4** ([Elferich et al., 2024](https://doi.org/10.7554/eLife.97227); [Rohou & Grigorieff, 2015](https://doi.org/10.1016/j.jsb.2015.08.008)); **Topaz** ([Bepler et al., 2019](https://doi.org/10.1038/s41592-019-0575-8); [Lovestam & Scheres, 2022](https://doi.org/10.1039/d2fd00034b)); **UCSF pyem** ([Asarnow et al., 2019](https://doi.org/10.5281/zenodo.3576630)); **SIDESPLITTER** ([Ramlaul et al., 2020](https://doi.org/10.1016/j.jsb.2020.107545)); **spIsoNet** ([Liu et al., 2025](https://doi.org/10.1038/s41592-024-02505-1)); **RECOVAR** ([Gilles & Singer, 2025](https://doi.org/10.1073/pnas.2419140122)); **3DFSC / Sphericity / SCF\* / Orientation Diagnostics** ([Wadell, 1935](https://doi.org/10.1086/624298); [Tan et al., 2017](https://doi.org/10.1038/nmeth.4347); [Baldwin & Lyumkis, 2020](https://doi.org/10.1016/j.pbiomolbio.2019.09.002), [2021](https://doi.org/10.1016/j.pbiomolbio.2020.06.003); [Peretroukhin et al., 2026](https://doi.org/10.64898/2026.08.11.744264)).
- **Upstream Open-Source Optimizations**: Genis Valentin & contributors ([`genisvalentin/relion`](https://github.com/genisvalentin/relion), `relion-opt-v16`, `feature/cpu-polishing` & PR #2); Moritz Thüning & contributors ([`moritztng/tt-cryo`](https://github.com/moritztng/tt-cryo)).
- **Public Benchmark Datasets**: **EMPIAR-10028** ([Wong et al., 2014](https://doi.org/10.7554/eLife.03080)), **EMPIAR-10204** ([Kato et al., EMD-6840](https://doi.org/10.6019/EMPIAR-10204)), **EMPIAR-10180** ([Plaschka et al., 2017](https://doi.org/10.1038/nature22799)), **EMPIAR-10164** ([Schur et al., 2016](https://doi.org/10.1126/science.aaf9620); Zenodo `10.5281/zenodo.11068319`), **EMPIAR-10045** ([Bharat & Scheres, 2016](https://doi.org/10.1038/nprot.2016.124)), **EMPIAR-10020** ([Fromm et al., 2015](https://doi.org/10.1016/j.jsb.2014.12.002)), **EMPIAR-10230** ([Fitzpatrick et al., 2017](https://doi.org/10.1038/nature23002)), and **EMPIAR-10019** ([Kudryashev et al., 2015](https://doi.org/10.1016/j.cell.2015.01.037)).
- **Prior Art & Trademarks**: Opt-in extensions (`--per_particle_scale`, `--dynamic_automask`, `--focused_mask`, `--reg_defocus_sigma`, `relion_neon_diag orient`) are independent clean-room GPL-2.0-or-later implementations for RELION's Bayesian framework drawing conceptual inspiration from the broader cryo-EM literature, including CryoSPARC ([Punjani et al., 2017](https://doi.org/10.1038/nmeth.4169), [2020](https://doi.org/10.1038/s41592-020-00990-8)) and Warp ([Tegunov & Cramer, 2019](https://doi.org/10.1038/s41592-019-0580-y)). See [`ATTRIBUTION.md`](ATTRIBUTION.md) for full details. *CryoSPARC* is a trademark of Structura Biotechnology Inc.; RELION-5 Neon is an independent open-source project and is not affiliated with, endorsed by, or sponsored by Structura Biotechnology Inc.

</details>
