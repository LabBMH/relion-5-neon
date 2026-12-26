# SideSplitter V1.2: RELION-5 Neon Standalone Build (GPL-3.0)

Standalone **GPL-3.0** build of [SideSplitter V1.2](https://github.com/StructuralBiology-ICLMedicine/SIDESPLITTER)
(upstream commit `4978ea3`, K. Ramlaul, C. M. Palmer, T. Nakane & C. H. S. Aylett) with:

1. **CPU Modernization (`sidesplitter_neon.patch`):**
   - Replaces POSIX pthread stride-`nthreads` false-sharing loops with OpenMP static-block loops (`#pragma omp parallel for schedule(static)`).
   - Replaces unconditional `FFTW_MEASURE` stalls with `FFTW_ESTIMATE` on 7-smooth boxes (and automatic `FFTW_MEASURE` when any box dimension has a prime factor `> 7`, `PERF-15`), plus optional `--wisdom <file>` / `SIDESPLITTER_WISDOM` cache import.
   - Fixes 64-bit (`size_t` / `int64_t`) voxel and Fourier array indexing across all modules.
   - Fixes the `nom`/`dn1`/`dn2` memory leak in `fouriers.c::get_spectrum`.
   - Adds `fseek(f, header->nsymbt, SEEK_CUR)` in `read_mrc` and writes `nsymbt = 0` in `write_mrc` so extended MRC headers never corrupt data reads or outputs.
   - Guards `count == 0` in `suppress.c` / `truncate.c` and zero-amplitude/empty shells (`n[i] == 0`, `cor1[i] == 0`, `cor2[i] == 0`) in `fouriers.c`.
   - Fixes `strip_ext()` to stop at `'/'` so dots in parent directory names never truncate output paths.
   - Adds opt-in `--gpu [id]`, `--j <N>`, `--wisdom <file>`, and `-h`/`--help` CLI flags.

2. **11 GB-Safe CUDA cuFFT Backend (`sidesplitter_gpu.cu`, opt-in `--gpu [id]`):**
   - Full parity across all 3 modes (`--rotfl`, default, and `--spectrum`) using `CUFFT_R2C` / `CUFFT_C2R` (FP32) with FP64 scalar reductions (`calc_fsc`, `get_spectrum`, `normalise`, `truncate`/`taper`).
   - Minimizes live VRAM with one shared `d_ko`, one shared `d_ori` (`--rotfl`), one shared cuFFT workspace (`cufftSetAutoAllocation(plan, 0)` + `cufftSetWorkArea`), and fused `calc_fsc` directly from `(d_ki1, d_ki2)` without allocating `d_ko2`.
   - Peak VRAM stays strictly below 11 GB (`352^3 <= 2.2 GB`, `384^3 <= 2.9 GB`, `448^3 <= 4.5 GB`, `512^3 <= 6.8 GB`).
   - Fuses `1 / N^3` normalization into Fourier weights **before** C2R FFT to prevent FP32 subnormal underflow on small-amplitude cryo-EM maps.
   - Queries `cudaMemGetInfo()` prior to allocation and falls back cleanly to CPU OpenMP if VRAM is insufficient or no CUDA device is available.

3. **License Isolation:**
   - SideSplitter is licensed under **GNU GPL-3.0**. This directory builds a strictly standalone executable (`sidesplitter_neon`) and is **never** linked into GPL-2.0-or-later `relion_lib`.

## Building

```bash
./build_sidesplitter.sh -j 16
```

This stages a clean copy of the read-only upstream source into sibling `../sidesplitter-neon/src_neon`, applies `sidesplitter_neon.patch`, compiles `../sidesplitter-neon/bin/sidesplitter_neon` (and `sidesplitter_stock` oracle), and leaves the upstream checkout untouched.

## Usage with RELION-5 Neon

Use the zero-deadlock `/dev/shm` wrapper `relion_sidesplitter_neon`:

```bash
export RELION_EXTERNAL_RECONSTRUCT_EXECUTABLE=/path/to/bin/relion_sidesplitter_neon
export SIDESPLITTER_GPU=0            # optional: opt-in GPU acceleration for both relion_external_reconstruct & sidesplitter_neon
export SIDESPLITTER_THREADS=16       # optional: override auto-detected thread count
export SIDESPLITTER_MASK=mask.mrc    # optional: override auto-detected solvent mask
```
