# TDB-EEG: Temporal Dirac–Bianconi networks for EEG workload decoding

Fresh start, 15 December 2026. Earlier code, documents and results were deleted;
only the checksum-verified raw STEW data in `data/raw` was kept.

## Status

- Phase 0 (setup): done. Local git repository; GitHub remote to be added.
- Phase 1 (theory): frozen. `theory/theory.pdf` holds every statement with full proofs;
  `verification/` checks each one numerically. `docs/THEORY_STATUS.md` records how we got there,
  including the claim that failed.
- Protocol: frozen as `docs/PROTOCOL_V1.md`.
- Phase 2 (code): pipeline written and unit-tested (`pytest`): loaders, preprocessing, graph,
  classical and neural models, nested LOSO runner, direction-flip test, flux check. No results yet.

## Data

- `data/raw/STEW Dataset`: 48 participants, rest and multitask, 14 channels, 128 Hz.
  Never edited. Check with `cd data/raw && sha256sum -c MANIFEST.sha256`.
- `data/raw/COG-BCI`: COG-BCI v4 (Hinss et al., Scientific Data 2023; Zenodo 7413650, CC BY 4.0),
  downloaded with MD5 checks by `download.sh`. Read directly from the zip files.

Raw and derived data are not tracked in git.

## Running

```
python -m pytest -q tests
python scripts/run_loso.py --dataset stew --data "data/raw/STEW Dataset" --out results/stew
python scripts/run_loso.py --dataset cogbci --data data/raw/COG-BCI --out results/cogbci
```

The runner resumes: finished (model, outer fold) files are skipped.

## Layout

- `theory/` final theory (LaTeX and PDF)
- `docs/` protocol and theory history
- `verification/` scripts that check every theorem and formula numerically
- `src/tdb_eeg/` the pipeline; `scripts/` entry points; `tests/` unit tests
