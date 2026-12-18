# spIsoNet-Neon (MIT): RELION-5 Fixes, Persistent `/dev/shm` Daemon, 11 GB AMP & GPU 3DFSC

Reproducible RELION-5 Neon integration for upstream **spIsoNet v1.0/v1.1**
(`IsoNet-cryoET/spIsoNet` @ commit `fc01e76`, MIT License; see verbatim [`LICENSE`](LICENSE)).
Never mutates the upstream checkout or the global RELION conda `site-packages`.
Note on optional runtime hook: `spIsoNet` itself is MIT-licensed; enabling the optional `neon_diag.fsc3d` GPU 3DFSC acceleration hook imports GPL-2.0-or-later code from `neon_tools/neon_diag/` at runtime (falling back to CPU `ThreeD_FSC` if absent).

## Contents

- `spisonet_neon.patch`: Audited unified patch applied cleanly to a fresh copy of upstream `spIsoNet`.
- `daemon.py`: Persistent `/dev/shm` worker daemon mirroring `neon_tools/blush/daemon.py` (`PR_SET_PDEATHSIG`, parent PID watchdog, `0o600` Unix socket, hot PyTorch/CUDA context, in-memory `half1`/`half2` barrier with error propagation, post-iteration VRAM release, and guaranteed `/dev/shm` + socket cleanup on `atexit`/`SIGTERM`/`SIGINT`).
- `apply_spisonet_neon.sh`: Reproducibly stages the patched runtime tree into sibling `../spisonet-neon/`.
- `../../scripts/python_spisonet.in`: Launcher template configured by CMake to `bin/relion_python_spisonet` and `bin/relion_spisonet_neon`.

## Key Fixes & Accelerations

1. **Zero `fire` Dependency:** Replaced `fire.Fire(ISONET)` with a stdlib `argparse` dispatcher covering all 7 `ISONET` subcommands (`reconstruct`, `fsc3d`, `fsd3d`, `whitening`, `combine_map`, `angular_whiten`, `check`) with upstream flag compatibility plus `--amp` / `--mixed_precision`.
2. **Upstream & RELION 5 Bugfixes:**
   - Fixed `spisonet.py:177` (`independent=True` half2 copy-paste bug that refined `halfmap1` twice).
   - Fixed `relion_wrapper.py:233-234` (`"string"` -> `'str'` on both `CUDA_VISIBLE_DEVICES` and `CONDA_ENV`).
   - Fixed `plot_metrics.py` (`matplotlib.use('agg')` before `import matplotlib.pyplot as plt`, plus `MPLBACKEND=Agg`).
   - Eliminated CWD races on `tmp.mrc` (atomic same-dir temp file + `os.replace`) and `theta_phi_angles.dat` (pure-Python STAR parser).
   - Regex-based RELION 5 `parse_filename()` handling final convergence (`run_class001_external_reconstruct.star`), underscores in `fn_out`, `iter >= 100`, and `_bodyNNN`.
   - Reads `_rlnPixelSize` directly from `sys.argv[1]` (eliminates `data_optics` blank-line `IndexError`).
   - Graceful fallback when `*_unfil.mrc` is absent (no `--solvent_correct_fsc` / `--solvent_mask`) and `resolution_initial = None` default (no `NameError` without `--ini_high`).
   - Gates redundant `*_backup.mrc` copies (~2 GB/iter on NAS) behind `ISONET_KEEP_BACKUPS=1` (default `False`).
   - Replaces `sleep 10` barrier with `0.05 s` atomic sentinel sync + PID liveness + error sentinel propagation (and sub-ms in-daemon barrier on single-node MPI).
3. **11 GB-Safe AMP & Direct In-Process Single-GPU Execution:**
   - Fixed all 3 AMP bugs in BOTH `network_n2n.py` and `network.py`: inner loop var no longer clobbers outer batch index `i`, restored missing `x2`/`beta` Noise2Noise terms in `network_n2n.py`, wrapped all `torch.fft.fftn`/`ifftn` in `autocast(enabled=False)` with `.float()` and batched `dim=(-3, -2, -1)`.
   - Auto-selects `bfloat16` (`GradScaler(enabled=False)`) on `sm_80+` when supported, and `float16` + `GradScaler(enabled=True)` on Turing `sm_75` (~6.9 GB at `bs=2`, ~3.7 GB at `bs=1` vs 13.4 GB FP32 OOM).
   - Direct in-process single-GPU train & predict path with in-RAM subvolume cropping (eliminating 2,000 `.mrc` subvolume files/iter, `mp.spawn`/`DDP`, and `tmp.npy` round-trips). `torch.compile` gated off by default with `_orig_mod` unwrap on save.
4. **Exact `(N, N, N)` GPU 3DFSC Hook:**
   - Uses `neon_diag.fsc3d.compute_3dfsc(..., compute_sphericity=False, write_3dfsc_mrc=None)` when `neon_diag` is on `PYTHONPATH` and rasterizes directly onto the exact `(N, N, N)` grid centered at `N // 2` (satisfying `assert FSC_curve.shape[0] == nz // 2` in `FSC_weighting()`), with clean fallback to CPU `ThreeD_FSC`.

## Staging & Usage

```bash
# Stage sibling spisonet-neon/ runtime tree
./neon_tools/spisonet/apply_spisonet_neon.sh /path/to/spIsoNet

# Drop-in RELION Refine3D external reconstructor (auto-manages persistent /dev/shm daemon)
export RELION_EXTERNAL_RECONSTRUCT_EXECUTABLE="relion_spisonet_neon"
export ISONET_AMP=True
export ISONET_EPOCHS=5

# Optional: explicit persistent daemon lifecycle
relion_spisonet_neon --daemon --socket /dev/shm/spisonet.sock --parent-pid $$ --gpu 0 --amp &
export ISONET_DAEMON_SOCKET=/dev/shm/spisonet.sock

# Standalone CLI
relion_spisonet_neon fsc3d half1.mrc half2.mrc --mask mask.mrc -o FSC3D.mrc
relion_spisonet_neon reconstruct half1.mrc half2.mrc --aniso_file FSC3D.mrc --mask mask.mrc --limit_res 3.5 --amp
```

## Environment Variables (`relion_wrapper`)

| Variable | Default | Description |
|---|---|---|
| `ISONET_AMP` | `True` | Enable 11 GB-safe AMP (`bfloat16` on `sm_80+`, `float16` + `GradScaler` on `sm_75`) |
| `ISONET_USE_DAEMON` | `True` | Use persistent `/dev/shm` worker daemon across iterations |
| `ISONET_DAEMON_SOCKET` | *(auto)* | Explicit Unix domain socket path for externally managed daemon |
| `ISONET_DAEMON_BARRIER` | *(auto)* | Force in-daemon (`1`) or file-sentinel (`0`) half1/half2 barrier |
| `ISONET_KEEP_BACKUPS` | `False` | Keep per-iteration `*_backup.mrc` copies (~2 GB/iter) |
| `ISONET_KEEP_LOWRES` | `False` | Preserve low-resolution information from `it000` |
| `ISONET_BATCH_SIZE` | *(auto=4)* | Override training batch size (e.g., `2` with `ISONET_ACC_BATCHES=2` for 3.7 GB VRAM) |
| `ISONET_ACC_BATCHES` | `2` | Gradient accumulation steps |
| `ISONET_EPOCHS` | `5` | Training epochs per iteration |
| `ISONET_N_SUBVOLUME` | `1000` | Subvolumes sampled in RAM per iteration |
| `ISONET_USE_COMPILE` | `False` | Opt-in `torch.compile` |
| `ISONET_EXT_RECON_GPU` | *(off)* | Optional `--gpu` argument forwarded to `relion_external_reconstruct` |
| `ISONET_EXT_RECON_THREADS` | *(off)* | Optional `--j` thread count forwarded to `relion_external_reconstruct` |
