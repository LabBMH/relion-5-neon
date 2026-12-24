---
name: Bug Report
about: Report a bug, numerical discrepancy, crash, or OOM in RELION-5 Neon
title: "[Bug]: "
labels: bug
---

## Describe the Bug
A clear and concise description of the issue (crash, OOM, numerical parity mismatch, or unexpected behavior).

## Environment
- **RELION-5 Neon commit / tag**: (e.g. `v5.0.11`)
- **GPU model(s) & VRAM**: (e.g. RTX 4090 24 GiB `sm_89`, RTX 3080 Ti 12 GiB `sm_86`)
- **CUDA & NVIDIA Driver version**: (output of `nvidia-smi` and `nvcc --version`)
- **CPU, RAM, OS, GCC, MPI**:

## Command & Reproduction Steps
Paste the exact CLI command (including any `RELION_*` environment variables) and box size / particle count:
```bash
# exact command here
```

## Self-Check / Isolation Results
If applicable, does setting the relevant `RELION_*=0` toggle avoid the issue, or does `RELION_*=2` report a mismatch?

## Logs / Error Output
Attach relevant stderr/stdout snippets or `run.err` output.
