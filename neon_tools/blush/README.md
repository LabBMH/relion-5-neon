# RELION-Blush: RELION-5 Neon Persistent Daemon & Patch (MIT)

Audited patch (`blush_neon.patch`) and persistent `/dev/shm` multi-GPU worker daemon (`daemon.py`) for upstream [`3dem/relion-blush`](https://github.com/3dem/relion-blush) (`ab48e63`, Copyright (c) 2023 3dem, MIT License).

## License

Redistributed under the **MIT License**; see verbatim upstream license in [`LICENSE`](LICENSE). Communicates with `relion_refine[_mpi]` strictly out-of-process via a Unix domain socket and `/dev/shm`.

## Applying

```bash
./neon_tools/blush/apply_blush_neon.sh /path/to/relion-blush
```
