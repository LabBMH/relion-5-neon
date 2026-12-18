# pyem v0.69: RELION-5 Neon Patch & Wrapper (GPL-3.0)

Audited patch (`pyem_v0.69_neon.patch`) and staging script (`apply_pyem_neon.sh`) for upstream [`asarnow/pyem`](https://github.com/asarnow/pyem) (`v0.69` @ `22f28768`, Daniel Asarnow & contributors).

## License & Isolation

- Licensed under **GNU General Public License v3.0**; see verbatim license text in [`LICENSE`](LICENSE).
- Runs strictly out-of-process via `relion_csparc2star` (`scripts/python_pyem.in`) and is **never** linked into RELION core binaries.

## Applying

```bash
./neon_tools/pyem/apply_pyem_neon.sh /path/to/pyem
```
