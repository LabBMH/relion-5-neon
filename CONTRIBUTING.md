# Contributing to RELION-5 Neon

Thank you for your interest in contributing to **RELION-5 Neon**! Because RELION-5 Neon is used for quantitative structural biology, all contributions must uphold strict cryo-EM mathematical correctness and open-source licensing discipline.

---

## Branch Workflow

- **`main`**: Protected, fully validated release branch. Never push experimental work directly to `main`.
- **`dev`**: Target branch for all feature branches and pull requests.
- **`upstream-ver5.1`**: Untouched upstream `3dem/relion` `ver5.1` (`e7823d26`) reference baseline. Never rewrite or commit to this branch.

To contribute:
1. Branch off `dev`: `git checkout -b feature/my-optimization dev`
2. Implement, test, and verify your changes against the requirements below.
3. Open a pull request targeting **`dev`**.

---

## Mandatory Engineering & Cryo-EM Standards

1. **Strict Gold-Standard & Math Preservation**:
   - Performance optimizations MUST preserve exact Gold-Standard half-set isolation (`_rlnRandomSubset`), EM/VDAM math, Friedel symmetry (`x = 0`), handedness, and CTF sign conventions against untouched Stock RELION 5.1.1.
   - Any new algorithmic behavior that changes mathematical outputs MUST be **strictly opt-in** (disabled by default when no flag is passed).
2. **Runtime Toggle & Live Self-Check (`=0|1|2`)**:
   - Every new performance optimization must expose an environment variable toggle `RELION_<FEATURE>=0|1|2` where:
     - `0` disables the optimization and falls back cleanly to the reference path,
     - `1` (default) enables the optimization,
     - `2` runs BOTH the optimized and reference paths side by side and asserts numerical parity (`REPORT_ERROR` on mismatch).
3. **Zero `--free_gpu_memory` & Cross-Arch Safety**:
   - Changes must compile cleanly into a single multi-architecture binary (`sm_75;sm_86;sm_89;sm_120`) and run with 0 OOMs on 11-12 GiB GPUs without requiring `--free_gpu_memory`.
   - Respect SLURM/cgroup CPU affinity (`sched_getaffinity`) and dynamic host RAM budgets (`MemAvailable`) so multi-tenant workstations are never oversubscribed.
4. **GPL-2.0-or-later License Isolation**:
   - Core RELION code under `src/` and `tests/` must remain strictly **GPL-2.0-or-later** compatible.
   - Companion recipes for GPL-3.0 or other external tools belong strictly under `neon_tools/` as out-of-process scripts/patches with their verbatim upstream `LICENSE` files.
5. **Testing & Benchmarks**:
   - Run the Catch2 test suite (`./bin/tests "[polish][cpu]"`) and `neon_tools/verify_relion_neon.sh`.
   - Include reproducible timings and numerical parity metrics (CC, FSC, max abs diff) on public datasets (such as EMPIAR-10028 or EMPIAR-10204) in your PR description.
   - Avoid private hostnames, internal filesystem paths, or unpublished biological datasets in code comments, tests, or documentation.
