# Topaz v0.3.21: RELION-5 Neon Patch & Persistent Daemon (GPL-3.0)

Audited patch (`topaz_v0.3.21_neon.patch`) and persistent AF_UNIX worker daemon (`daemon.py`) for upstream [`tbepler/topaz`](https://github.com/tbepler/topaz) (`v0.3.21` @ `021faba2`, Tristan Bepler et al.) with the MRC-LMB helical `--filaments` extension (Sofia Lovestam & Sjors H.W. Scheres).

## License & Isolation

- Licensed under **GNU General Public License v3.0**; see verbatim license text in [`LICENSE`](LICENSE).
- Runs strictly out-of-process (`relion_python_topaz` / Unix socket daemon) and is **never** linked into RELION core binaries.

## Applying

```bash
./neon_tools/topaz/apply_topaz_neon.sh /path/to/topaz
```
