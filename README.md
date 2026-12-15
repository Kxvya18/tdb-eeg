# TDB-EEG: Temporal Dirac–Bianconi networks for EEG workload decoding

Fresh start, 15 December 2026. Earlier code, documents and results were deleted;
only the checksum-verified raw STEW data in `data/raw` was kept.

## Status

- Phase 0 (setup): done. Local git repository; GitHub remote to be added.
- Phase 1 (theory): frozen. `theory/theory.pdf` holds every statement with full proofs;
  `verification/` checks each one numerically. `docs/THEORY_STATUS.md` records how we got there,
  including the claim that failed.
- Protocol: frozen as `docs/PROTOCOL_V1.md`.
- Phase 2 (code): next. No model code and no results yet.

## Data

- `data/raw/STEW Dataset`: 48 participants, rest and multitask, 14 channels, 128 Hz.
  Never edited. Check with `cd data/raw && sha256sum -c MANIFEST.sha256`.
- Second dataset (planned): COG-BCI (Hinss et al., Scientific Data 2023), 64 channels,
  MATB at three difficulty levels, CC BY 4.0. Not downloaded yet.

Raw and derived data are not tracked in git.

## Layout

- `theory/` final theory (LaTeX and PDF)
- `docs/` protocol and theory history
- `verification/` scripts that check every theorem and formula numerically
