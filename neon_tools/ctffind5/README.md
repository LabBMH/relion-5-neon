# CTFFIND 5.0.2: RELION-5 Neon Standalone Build

Standalone native CPU build recipe and math-preserving performance patch for **CTFFIND 5.0.2** (`timothygrant80/cisTEM` @ `455de9a1`, Johannes Elferich, Alexis Rohou, Timothy Grant, and Nikolaus Grigorieff).

## License & Copyright

- Upstream source code in `ctffind5_neon_perf.patch` is redistributed under **The Janelia Research Campus Software License 1.2** (`Copyright (c) 2017, Howard Hughes Medical Institute, All rights reserved.`), included verbatim in [`LICENSE`](LICENSE).
- Compiled binaries linked against FFTW3 are distributed under **GPL-2.0-or-later** per upstream `cisTEM` `FFT_LICENSE_NOTE`.
- This tool builds as a strictly standalone CPU executable (`ctffind5_neon`, zero CUDA) and is never linked into `relion_lib`.

## Building

```bash
./neon_tools/ctffind5/build_ctffind5.sh /path/to/cisTEM
```
