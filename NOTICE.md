# Provenance

The first-order physics comes from this research project's PyTorch implementation.
`SOURCE_MANIFEST.json` records the source and packaged hashes. The optional
second-order particle model adds acceleration and damping while retaining the
project's time-varying particle masses.

Scientific reference: **Wasserstein Residuals: Learning Gradient Flows from Population Dynamics**;
method name **Stitching**. Official implementation and its license:
https://github.com/BasisResearch/wasserstein-residuals

Second-order reference: **Simulation-Free Learning of Population Dynamics with
Wasserstein Lagrangian Residuals** (Double-Stitch), https://arxiv.org/abs/2610.03679.

The independent local-growth model and auxiliary OT/Sinkhorn/rollout terms are
project extensions. This code release makes no claim to reproduce the exact
official balanced training experiment or to identify measured cell lineages.
Dependencies retain their respective licenses. No project-wide publication
license is assigned here on the owner's behalf.
