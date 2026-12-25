# Shared study runtime

Keep this package alongside sections 01–07 when copying the repository.

- `execution.py` verifies input, implementation, parameter and output hashes. The default result path is `outputs/current/<task>/`. `prefer_saved` reuses matching completed work and computes missing tasks. `recompute` replaces the selected result after successful export.
- `case_paths.py` resolves original and prepared inputs. `PIMQC_CASE_RAW` and `PIMQC_CASE_OUTPUT` support external locations.
- `config_files.py` fingerprints the primary TOML and its declared advanced TOML.
- `file_identity.py` and `table_io.py` verify files and write scientific tables. Each notebook displays its own figures inline.

Execution locks, recovery state and local audit records live under the repository-root `.codex/` directory. Scientific outputs include a manifest with required products and SHA-256 hashes.
