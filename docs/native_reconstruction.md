# Native reconstruction method

The native workflow fits every supplied time point by jointly optimizing a
Gaussian-mixture density path and its structured dynamics. It is independent
of any particular dataset, encoder or biological time unit.

## Mathematical objects

At time t, the fitted density is

\[
\rho_t(x)=\sum_{i=1}^{K}\exp(\ell_i(t))K_h(x-z_i(t)),
\qquad M(t)=\sum_i\exp(\ell_i(t)).
\]

`trajectories` stores the center coordinates z at the time grid; `log_masses`
stores ell. Both are trainable arrays. The diagonal Gaussian bandwidth h is
fixed after initialization. Each kernel integrates to one, so total mass is
the sum of the component masses. A known initial count C0 converts mass to
the fitted count C0 M(t).

The structured transport and local growth fields are

\[
v=-\nabla V_\theta-D\nabla\log\rho-\nabla(W_\theta*\rho),
\qquad g=g_\psi(t,x).
\]

The potential and interaction are scalar neural networks; their analytic
gradients are differentiated through during training. The interaction is
radial and symmetric. The entropy coefficient D is positive. Growth is learned
independently and can vary with position and time.

## Training objective

The objective combines:

1. Negative log likelihood of training cells under the normalized native KDE.
2. Squared log error between the native total mass and supplied count targets.
3. Transport and growth residuals tying the optimized density path to v and g.
4. Growth regularization, training-support safeguards and an ESS penalty.

The residuals evaluate both component centers and KDE query points. The induced
KDE velocity is the responsibility-weighted center derivative; the induced
growth is the responsibility-weighted logmass derivative. The field equations
and the complete numerical loss are implemented in `physics/model.py` and
`physics/experimental.py`. Their frozen source hashes remain in
`SOURCE_MANIFEST.json`.

The native workflow uses the `fixed` core configuration: free local growth,
fixed bandwidth, potential, entropy and interaction. Consecutive-time OT gives
an initial path. The path and the fields then optimize jointly. Endpoint mass
supervision is optional and disabled by default.

Set `rollout_mass_weight_1` or `rollout_mass_weight_3` to penalize squared log
total mass error after one or three observed intervals. `rollout_mass_every`
and `rollout_mass_steps` control update cadence and Heun substeps per interval,
respectively, and both default to 4. Three-interval mode `terminal` supervises
the final endpoint. `all_endpoints` keeps the state continuous and supervises
all three endpoints. `reset_endpoints` uses the same sampled windows and targets
but starts each interval from a fitted state. Both all-endpoint modes weight
each target inversely by its window coverage to equalize its expected weight.
Fitted starts are detached and gradients flow through the integrated field.

Use `--start-checkpoint` with `train-native` or `all-native` to branch from the
weights of a fitted native checkpoint for the same prepared data. Each branch
starts a fresh optimizer and learning rate schedule.

The [continuous growth preset](../configs/native_continuous_growth.json)
uses `all_endpoints`, eight Heun substeps per observed interval and one
auxiliary update every four optimizer steps. It requires at least four
observed times. Use it with `--config` in `train-native` or `all-native`.

## Optional second-order dynamics

The [second-order preset](../configs/native_second_order.json) sets
`dynamics_order` to `2`, `damping` to `1.0` and `acceleration_weight` to `1.0`.
The default native workflow uses first-order dynamics. In second-order mode,
the fitted state at each knot includes position \(z_i\), velocity \(u_i\), and
log mass \(\ell_i\). The structured field is interpreted as a force per unit
mass \(F_\theta[\rho]\), with the equations

\[
\dot z_i=u_i,\qquad
\dot u_i=F_\theta[\rho_t](t,z_i)-\gamma u_i,\qquad
\dot\ell_i=g_\psi(t,z_i).
\]

Nonnegative `damping` fixes \(\gamma\) in inverse model-time units. The positive
`acceleration_weight` scales the acceleration residual. The loss applies
trapezoidal constraints for position, velocity and log mass using each knot
interval's duration. The count and normalized shape losses also supervise this
mode. The mass source carries the local particle velocity, so changing particle
mass adds no recoil term to its acceleration. This is a nonconservative
adaptation of the residual approach in [Wasserstein Residuals](https://arxiv.org/abs/2607.04738)
and [Double-Stitch](https://arxiv.org/abs/2610.03679).

```bash
sctrajectory train-native --data outputs/data/cells --output-root outputs \
  --run cells_second_order --steps 12000 --particles 96 --nodes 33 \
  --seed 20261029 --config configs/native_second_order.json --device cpu
```

Use a checkpoint from the same dynamics order for `--start-checkpoint`.
The following command independently rolls out a frozen checkpoint. It accepts
either dynamics order and supports `cpu`, `mps` and `cuda`.

```bash
sctrajectory rollout-native --data outputs/data/cells --output-root outputs \
  --run cells_second_order_rollout \
  --checkpoint outputs/models/cells_second_order/selected.pt \
  --device cpu --dtmax 0.05 --max-cells 256 --seed 20261029
```

The rollout starts from sampled observed cells at the first time, with equal
initial weights. Use the same `--seed` and `--max-cells` for paired runs on the
same prepared data. Second-order initial velocities are KDE-weighted averages
of the fitted first-time knot velocities at those starting locations. Heun
integration advances the state continuously without resets or projections. The
command also repeats the rollout with half the maximum step size for a
step-size sensitivity check. Native checkpoint selection remains based on the
directly fitted density and count.

## Selection and evaluation

At each observed time, cells have three disjoint roles:

| Split | Use |
|---|---|
| Training | Optimize the density path and fields |
| Validation | Select a checkpoint using native KDE SWD plus weighted absolute logmass error |
| Evaluation | Score the selected density on reserved cells at the same time |

All supplied times enter fitting. This is an all-time reconstruction endpoint.
Direct count fit and native density fit are the primary outputs. Independent
field integration is a separate diagnostic in the legacy `validate` workflow;
it does not determine the native checkpoint selection score.

W1/W2/SWD compare full-dimensional draws from the fitted Gaussian mixture with
evaluation cells. Analytic RBF MMD includes kernel variance directly. Plots use
a training-only PCA2 display, with the same projected kernel covariance for
observations and model. One-dimensional input uses density curves. Time labels
in plots and tables are converted back to physical units.

## Code map

| File | Responsibility |
|---|---|
| `native_data.py` | Input checks, count targets, physical-time mapping and cell splits |
| `native.py:make_model` | Deterministic network initialization |
| `native.py:native_validation` | Direct KDE and total-mass checkpoint selection |
| `native.py:fit_native` | Minibatches, joint optimization, logs and immutable checkpoints |
| `native_evaluate.py:evaluate_native` | Direct count table, full-dimensional metrics and prediction archive |
| `native_plot.py:plot_native` | Exploratory count curves and native/observed density plots |
| `physics/` | Shared scalar networks, KDE calculus, residuals and distribution metrics |

## Generic input

```python
import numpy as np

np.savez_compressed(
    "input.npz",
    X=fixed_coordinates,       # shape [cells, features], finite
    time=physical_time_labels, # shape [cells], numeric, at least two times
    # Optional count_times[T] and counts[T], one positive count per time.
)
```

Coordinates can come from PCA, an autoencoder or another fixed representation.
Prepare that representation according to the intended experiment before using
this package. Feature scales are retained; use a meaningful common coordinate
scale across time. Counts default to captured-cell counts before splitting.
For absolute population mass, supply appropriate counts and sampling metadata.

Optional `train_rows`, `validation_rows` and `evaluation_rows` preserve an
existing partition. Supply all three together; every time must appear in each
split, with at least two training cells. Otherwise preparation creates an
80/10/10 split by default. Raw GEO processing and encoder fitting are external
to this method package.

Physical time maps affinely to [0, 4] by default; irregular intervals retain
their relative lengths. Change `--model-time-span` explicitly when required.
Growth rates use inverse model-time units. Physical time equals
`time_offset + time_scale * model_time`.

## Reproduce on any prepared coordinates

```bash
sctrajectory prepare-native --input input.npz --output outputs/data/cells
sctrajectory all-native --data outputs/data/cells --output-root outputs \
  --run cells_native --steps 12000 --particles 96 --nodes 33 \
  --seed 20261029 --config configs/native.json --device mps
```

Use `--device cuda` for training on a GPU server with CUDA-enabled PyTorch.
Use `--device cpu` for CPU training. Native evaluation runs on CPU. Outputs are
separated into `models/`, `results/`, `logs/` and `figures/_drafts/`. Choose a
fresh run name when repeating an experiment.

`selected.pt` is selected by the declared native validation criterion.
`final.pt` always stores the last optimization step. Evaluate the last step
separately without changing the selected result:

```bash
sctrajectory evaluate-native --data outputs/data/cells --output-root outputs \
  --run cells_native --checkpoint outputs/models/cells_native/final.pt
```

The reports are `native_selected.json/csv/md` and `native_final.json/csv/md`.
Figure names include the checkpoint label. The JSON records source/input/model
hashes, sample sizes, time mapping and individual per-time results. Training
checkpoints contain a source snapshot for reproducibility.

## Small complete example

```bash
sctrajectory demo --output outputs/raw_demo.npz
sctrajectory prepare-native --input outputs/raw_demo.npz --output outputs/data/demo
sctrajectory all-native --data outputs/data/demo --output-root outputs \
  --run demo_native --steps 20 --particles 16 --nodes 9 --device cpu
```

This example checks the software pipeline. Twenty updates are not a scientific
performance benchmark. The implementation extends Wasserstein Residuals /
Stitching with free nonconservative mass, local growth and soft safeguards;
the original method is credited in the repository README and NOTICE.
