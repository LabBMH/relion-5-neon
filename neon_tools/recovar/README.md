# RELION-5 Neon: RECOVAR v1.0.0b1 Companion Integration

MIT-licensed installer and VRAM/persistence-safe launcher wrapping upstream
[RECOVAR](https://github.com/ma-gilles/recovar) (`v1.0.0b1`, MIT) in a strictly
isolated Python 3.11 + JAX CUDA 12 conda environment (`recovar-neon`).

## Isolation Guarantees

- **Zero mutation of `relion-5.0`**: RECOVAR requires Python >= 3.11 and JAX 0.9+
  (`jax[cuda12]`), so it lives exclusively in its own conda environment
  (`recovar-neon`, configurable via `RECOVAR_ENV_NAME` / `RECOVAR_ENV_PREFIX`).
  `install_recovar_env.sh` explicitly refuses to target `relion-5.0`.
- **Zero mutation of upstream source checkout**: `install_recovar_env.sh` stages a
  temporary copy of the read-only local RECOVAR source checkout before running
  `pip install "${STAGE_DIR}[gpu]"`, preventing `setuptools_scm` from creating
  `recovar/_version.py` or `*.egg-info` in the upstream checkout.
- **Prebuilt custom CUDA XLA FFI library**: compiles `libcuda_backproject.so`
  once into `<ENV_PREFIX>/lib/recovar/libcuda_backproject.so` via
  `recovar build_custom_cuda --output ...`, eliminating `~/.cache/recovar/cuda`
  permission issues and multi-node rebuild races.

## Installation

```bash
./neon_tools/recovar/install_recovar_env.sh --recovar-src /path/to/recovar
```

Common options / environment overrides:

- `--env-name NAME` / `RECOVAR_ENV_NAME` (default: `recovar-neon`)
- `--env-prefix PATH` / `RECOVAR_ENV_PREFIX` (default: `<CONDA_BASE>/envs/recovar-neon`)
- `--recovar-src DIR` / `RECOVAR_SRC` (path to upstream `recovar` checkout)
- `--nvcc PATH` / `NVCC` (auto-detects `nvcc` on `PATH`, `/usr/local/cuda-12.8/bin/nvcc`, `/usr/local/cuda/bin/nvcc`, etc.)
- `--force-cuda-build`: force recompilation of `libcuda_backproject.so`
- `--recreate`: delete and recreate the `recovar-neon` conda environment
- `--skip-gpu-check` / `RECOVAR_SKIP_GPU_CHECK=1`: skip live `jax.devices()` CUDA probe (CPU-only install verification)

## Runtime Launcher (`relion_recovar` / `launcher.py`)

Invoke through the configured RELION wrapper (`relion_recovar`) or directly via
`<recovar-neon>/bin/python neon_tools/recovar/launcher.py`:

```bash
relion_recovar pipeline particles.star -o recovar_out --mask mask.mrc
relion_recovar analyze recovar_out --zdim 4
relion_recovar compute_state recovar_out -o states --zdim 4 --Bfactor -100
```

### Built-in Safety Features

1. **JAX Allocator Hygiene**
   - Defaults `XLA_PYTHON_CLIENT_PREALLOCATE=false` (retaining JAX's fast
     on-demand BFC allocator unless already set by the user).
   - `XLA_PYTHON_CLIENT_ALLOCATOR=platform` is **never** set by default; opt in
     with `RECOVAR_PLATFORM_ALLOCATOR=1` if troubleshooting severe fragmentation.
2. **Prebuilt CUDA FFI Path & Headless Plotting**
   - Automatically exports `RECOVAR_CUDA_LIB=<env_prefix>/lib/recovar/libcuda_backproject.so`
     when present and not overridden.
   - Defaults `MPLBACKEND=Agg`.
3. **Subcommand-Aware, `--help`-Safe, `CUDA_VISIBLE_DEVICES`-Respecting VRAM Guards**
   - `-h` / `--help` and empty invocations pass through untouched.
   - Queries free VRAM of the **first visible GPU** honoring `CUDA_VISIBLE_DEVICES`
     (integer index or GPU UUID; `""` / `NoDevFiles` / `-1` treated as CPU-only).
   - **`pipeline` only**: if neither `--downsample` nor `--no-downsample` is passed,
     injects `--downsample 128` for free VRAM `<= 16 GiB` and `--downsample 192`
     for free VRAM in `(16, 24.5]` GiB (preventing 256^3 basis OOM on 11-24 GB GPUs).
   - **9 verified heavy-GPU subcommands only** (`pipeline`, `pipeline_with_outliers`,
     `analyze`, `compute_state`, `compute_trajectory`,
     `reconstruct_from_external_embedding`, `junk_particle_detection`,
     `outlier_detection`, `run_test_dataset`): injects `--gpu-budget-gb` (~80% of
     visible free VRAM, floor `4.0 GiB`) when absent, and `--low-memory-option`
     when free VRAM `<= 12 GiB` and neither `--low-memory-option` nor
     `--very-low-memory-option` was passed.
4. **Persistence-Safe NVMe Scratch Staging (`pipeline`)**
   - When `-o` / `--outdir` is provided and `<outdir>/downsampled` does not yet
     exist, stages downsampling on local NVMe (`/tmp/recovar_scratch_<uid>_<pid>/downsampled`)
     via symlink to keep heavy random I/O off network HDD NAS.
   - On exit (in `finally`), copies `downsampled/` to `<outdir>/downsampled.tmp_<pid>`,
     removes the symlink, atomically renames to `<outdir>/downsampled`, and always
     removes `/tmp/recovar_scratch_<uid>_<pid>` so downstream `analyze` and
     `compute_state` work seamlessly with zero `/tmp` leaks.

### Launcher-Only Flags

- `--neon-dry-run`: print effective environment, visible GPU VRAM probe,
  injected flags, staging plan, and resolved command without executing `recovar`.
- `--no-nvme-scratch`: disable `/tmp` NVMe staging for `pipeline`.
- `--ephemeral-scratch`: stage `downsampled/` on `/tmp` during `pipeline` but
  discard it on exit instead of persisting back into `<outdir>/downsampled/`.
