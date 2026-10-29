# Experiment log

## 2026-10-08 — Initial scTrajectory repository

- Adopted the user-selected repository name `scTrajectory`.
- Preserved the numerical implementation from the portable reconstruction package.
- Added installable package metadata and the `sctrajectory` command.
- Added standalone usage, source provenance and current positive/negative results.
- Excluded local paths, cell-level arrays, trained weights and runtime caches from Git.
- Retained the Python import namespace `stitching_reconstruction` for compatibility.
- This publication does not train or change the existing real-data models.

## 2026-10-29 — Generic native method release

Added dataset-independent all-time data preparation, free-mass joint fitting, native density/count checkpoint selection, evaluation and diagnostic plots. Preserved legacy held-time commands. Reorganized/annotated public APIs, added seven native contracts, formatted code and verified unchanged core syntax trees. Verification used synthetic MPS/CPU workflows and exact existing-checkpoint replay; this release performs no new real-data training.
