# scTrajectory

**Single-cell trajectory reconstruction with population transport and local growth.**

scTrajectory jointly fits population trajectories, particle masses, a structured
velocity field and heterogeneous local growth from time-indexed cell snapshots.
It extends the trajectory/KDE residual approach of
[Stitching](https://github.com/BasisResearch/wasserstein-residuals).

**中文：单细胞轨迹重构与局部生长动力学。**
[通用原生重构方法与运行说明](docs/native_reconstruction.zh-CN.md) ·
[中文方法与完整命令](docs/method_and_usage.zh-CN.md) ·
[Current results](docs/current_results.md) ·
[Verification record](VERIFIED_RUN.md)

## Native reconstruction workflow (v1.1)

This is a dataset-independent method: input fixed coordinates, time labels and
optional count targets, then jointly fit population paths, free particle masses
and structured dynamics. The native workflow selects checkpoints from the
directly fitted density and total mass. It supports any number of observed time
points, irregular intervals and one or more feature dimensions.

```bash
sctrajectory prepare-native --input input.npz --output outputs/data/cells
sctrajectory all-native --data outputs/data/cells --output-root outputs \
  --run cells_native --steps 12000 --particles 96 --nodes 33 \
  --config configs/native.json --device mps
```

`input.npz` contains `X[cells, features]` and physical `time[cells]`.
Optional `count_times`/`counts` specify one count per time. Optional training,
validation and evaluation row arrays preserve an existing partition. Without
them, preparation creates disjoint within-time 80/10/10 cell splits.

The reports include per-time direct count errors, full-dimensional native KDE
distribution metrics and observed/fitted density plots. Both the selected and
last-step models are saved. Read the [method, equations, API map and complete
examples](docs/native_reconstruction.md) before using your own data.

Use `--device cuda` to train on a server with CUDA-enabled PyTorch, or `--device cpu`
for CPU training. `CUDA_VISIBLE_DEVICES` selects the GPUs available to the process.
A 20-step synthetic example is provided in the method guide. Cell-level data and
trained weights are kept outside the source repository.

For datasets with at least four observed times, the [continuous growth preset](configs/native_continuous_growth.json)
adds mass supervision at all three endpoints of a continuous rollout window.
Use `--config configs/native_continuous_growth.json` with `train-native` or
`all-native`. The [continuation example](docs/native_reconstruction.zh-CN.md#连续生长监督预设)
starts from an existing native checkpoint.

The optional [second-order preset](configs/native_second_order.json) fits particle
velocities alongside positions and log masses, with a damped acceleration law
and local growth. Use `rollout-native` to evaluate either order from sampled
cells at the first observed time. The [native guide](docs/native_reconstruction.md#optional-second-order-dynamics)
has the training and rollout commands, and the [Chinese guide](docs/native_reconstruction.zh-CN.md#可选二阶动力学)
explains the same workflow.

## What it does

- Reconstructs weighted particle paths from fixed single-cell coordinates.
- Learns transport from a scalar potential, entropy and symmetric interactions.
- Learns a separate local growth field, with visible counts constraining mass.
- Exports optimized paths, path derivatives, KDE-induced fields and learned fields separately.
- Freezes the fitted model and integrates it again from initial conditions.
- Evaluates held-time distributions with exact empirical W1/W2 and RBF MMD²,
  together with mass, ESS, remote paths and step-size sensitivity.

This is a **research implementation**. Current pilots do not establish a general
accuracy advantage over classical OT or identify measured cell velocities.
Captured-cell counts are sampling proxies, and reconstructed paths are population
components rather than observed cell lineages. Local growth and auxiliary OT losses
are project extensions, not the original balanced Stitching experiment.

## Install

Tested with Python 3.9.25 and PyTorch 2.8.0 on macOS arm64. Apple MPS is the default
training/integration device; CPU evaluation statistics use float64.

```bash
git clone https://github.com/wanghongye200211/scTrajectory.git
cd scTrajectory
python -m pip install -e .
sctrajectory --help
```

Alternatively, install `requirements.txt` and use `bash run.sh`. Set `PYTHON` to
the desired interpreter if needed. The requested training device must be
available. The direct native evaluation runs on CPU.

## Synthetic example

The example creates its own input and holds out the middle time point. Twenty
updates check the software workflow; they are not sufficient training for a
performance claim.

```bash
sctrajectory demo --output ./outputs/data/raw_demo.npz
sctrajectory prepare --input ./outputs/data/raw_demo.npz \
  --output ./outputs/data/demo --holdout 0.5
sctrajectory all --data ./outputs/data/demo --output-root ./outputs \
  --run demo_baseline --arm baseline --steps 20 --particles 16 --nodes 9 \
  --config configs/smoke.json --device mps
```

## Your data

Supply an NPZ containing `X[N,d]` and `time[N]`. Coordinates must already be
prepared; for strict held-time evaluation, fit the encoder or spatial transform
without held-time cells. Optional `count_times[T]` and `counts[T]` override captured
cell counts at visible times. Raw GEO download, transcriptome QC and encoder
training are outside this package.

```bash
sctrajectory prepare --input input.npz --output ./outputs/data/cells --holdout 36
sctrajectory train --data ./outputs/data/cells --output-root ./outputs \
  --run cells_baseline --arm baseline --steps 4000 --device mps
```

`baseline` uses the core free-local-growth model and soft trajectory safeguards.
`time_rollout` adds Sinkhorn, OT displacement supervision, a differentiated endpoint
rollout loss and richer time features. Both use consecutive visible-time OT
initialization; the extra OT teacher is not measured lineage information.

## Optional frozen-field and held-time workflow

```bash
CHECKPOINT=./outputs/models/cells_baseline/selected.pt
sctrajectory export --data ./outputs/data/cells --output-root ./outputs \
  --run cells_baseline --checkpoint "$CHECKPOINT" --device mps
sctrajectory validate --data ./outputs/data/cells --output-root ./outputs \
  --run cells_baseline --checkpoint "$CHECKPOINT" --device mps
sctrajectory plot --data ./outputs/data/cells --output-root ./outputs --run cells_baseline
```

The first stage jointly fits paths and fields. Validation uses the same frozen
field parameters but recomputes density from the evolving integration cohort,
without future fitted centers or path resets. It tests model consistency and
held-time interpolation, not independent biological velocity truth.

## Files and reproducibility

| Path | Purpose |
|---|---|
| `src/stitching_reconstruction/` | Portable implementation; import name retained for compatibility |
| `configs/` | Smoke-test settings and trajectory constraints |
| `tests/test_contracts.py` | Mathematical and pipeline contracts |
| `scripts/verify_delivery.py` | Optional replay against an existing research workspace |
| `SOURCE_MANIFEST.json` | Shared physics source and release provenance |
| `docs/` | Equations, commands, results and project records |

Outputs are separated into `data`, `models`, `results`, `logs` and
`figures/_drafts` under the chosen output directory. Checkpoints, raw cell data,
machine-specific paths, caches and credentials are not bundled in the repository.

```bash
python -m unittest discover -s tests -v
```

Ten contracts cover analytic gradients, reaction continuity, held-time isolation,
rollout independence, analytic integration, checkpoint parity and time handling.
See [NOTICE.md](NOTICE.md) for attribution. An open-source license has not yet been
selected for the project; dependency licenses remain unchanged.
