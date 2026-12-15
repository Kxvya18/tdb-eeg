# TDB-EEG: Temporal Dirac–Bianconi networks for EEG workload decoding

Fresh start, 15 December 2026. Earlier code, documents and results were deleted;
only the checksum-verified raw STEW data in `data/raw` was kept.

## Status

- Phase 0 (setup): in progress. Local git repository; GitHub remote to be added.
- Phase 1 (theory): Theorem 1 proved and verified. The planned Dirac-specific
  direction theorem does not hold in its intended form; see `docs/THEORY_STATUS.md`.
- No model code and no new results yet.

## Data

- `data/raw/STEW Dataset`: 48 participants, rest and multitask, 14 channels, 128 Hz.
  Never edited. Check with `cd data/raw && sha256sum -c MANIFEST.sha256`.
- Second dataset (planned): COG-BCI (Hinss et al., Scientific Data 2023), 64 channels,
  MATB at three difficulty levels, CC BY 4.0. Not downloaded yet.

Raw and derived data are not tracked in git.

## Layout

- `docs/` theory and protocol documents
- `verification/` scripts that check every theorem and formula numerically
