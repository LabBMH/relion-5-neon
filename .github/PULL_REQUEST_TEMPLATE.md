## Summary
Concise description of the change, affected subsystem(s), and motivation.

## Target Branch
- [ ] Targets `dev` (not `main` or `upstream-ver5.1`)

## Cryo-EM Correctness & Verification Checklist
- [ ] Strictly math-preserving vs Stock RELION 5.1.1 (or strictly opt-in and OFF by default)
- [ ] Gold-Standard half-set isolation verified
- [ ] Exposes `RELION_*=0|1|2` toggle (with `=2` live self-check passing)
- [ ] Zero `--free_gpu_memory` required; verified VRAM/RAM safety on 11-24 GiB GPUs
- [ ] CTest suite passes (`ctest --output-on-failure`)
- [ ] No private hostnames, local paths, or unpublished datasets included
- [ ] GPL-2.0-or-later compatibility preserved for all core binaries

## Benchmark & Parity Summary
Provide dataset (e.g. EMPIAR-10028 / EMPIAR-10204), hardware specs, wall times, peak VRAM/RAM, and numerical parity metrics (CC, FSC, max diff).
