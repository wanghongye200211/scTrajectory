# Project index

| Project | Code | Model outputs | Diagnostics | Status |
|---|---|---|---|---|
| scTrajectory | `src/stitching_reconstruction` | `<output-root>/models/<run>` | `<output-root>/figures/_drafts/<run>` | Research implementation |

The repository contains the portable reconstruction/validation workflow, its
tests, configurations and documentation. Heavy numerical artifacts are generated
outside version control. This code delivery does not require final paper panels;
the plotting command generates draft PNG/PDF/SVG diagnostics with provenance.

- [Usage and equations](method_and_usage.zh-CN.md)
- [Current results](current_results.md)
- [Experiment log](experiment_log.md)
- [Figure index](figure_index.md)

## Version1.1 native method

Generic fixed-coordinate input, arbitrary time points and feature dimension, optional count targets, native joint fitting and reserved-cell evaluation. See [method guide](native_reconstruction.md), `configs/native.json`, `native_data.py`, `native.py`, `native_evaluate.py` and `native_plot.py`.
