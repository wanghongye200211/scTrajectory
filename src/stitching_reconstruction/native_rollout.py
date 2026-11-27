"""Roll frozen native fields forward from a common cohort of real initial cells."""

import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist
from scipy.special import logsumexp, softmax
import torch

from .evaluate import trace
from .io import device, digest, folders, fresh, load_model, tensor
from .native_data import load_native
from .physics.distribution_metrics import metric_values
from .physics.second_order import SecondOrderStitching, integrate_phase


@torch.no_grad()
def _trace_phase(model, x, u, lm, times, dtmax):
    positions = [x[0].cpu().numpy().copy()]
    velocities = [u[0].cpu().numpy().copy()]
    log_masses = [lm[0].cpu().numpy().copy()]
    for left, right in zip(times[:-1], times[1:]):
        steps = max(1, math.ceil((right - left) / dtmax))
        x, u, lm = integrate_phase(
            model, x, u, lm, x.new_tensor([left]), x.new_tensor([right]), steps
        )
        if not all(torch.isfinite(state).all() for state in (x, u, lm)):
            raise FloatingPointError(
                f"Nonfinite second-order rollout from {left:g} to {right:g}."
            )
        positions.append(x[0].cpu().numpy().copy())
        velocities.append(u[0].cpu().numpy().copy())
        log_masses.append(lm[0].cpu().numpy().copy())
    return dict(
        positions=np.stack(positions),
        velocities=np.stack(velocities),
        log_masses=np.stack(log_masses),
    )


def _sample_rows(rows, cap, seed):
    if len(rows) <= cap:
        return np.sort(rows)
    return np.sort(np.random.default_rng(seed).choice(rows, cap, replace=False))


def _counts(log_masses, reference_count):
    with np.errstate(over="raise", invalid="raise", under="ignore"):
        counts = reference_count * np.exp(logsumexp(log_masses.astype(float), axis=1))
    if not np.isfinite(counts).all() or (counts <= 0).any():
        raise FloatingPointError("Non-finite or zero predicted total count.")
    return counts


@torch.no_grad()
def rollout_native(
    checkpoint,
    data,
    output_root,
    run,
    devname="cpu",
    dtmax=0.025,
    max_cells=128,
    seed=20261029,
):
    """Score a no-reset rollout on held-out cells at the observed times.

    Both solvers start at the same real coordinates with equal particle mass
    summing to one. Second-order velocities are inferred at these coordinates
    from the fitted initial nodes. Results use half the requested step cap;
    the coarser run estimates numerical sensitivity.
    """
    if not math.isfinite(dtmax) or dtmax <= 0 or max_cells < 2:
        raise ValueError("Require a finite positive dtmax and max_cells >= 2.")
    output = folders(output_root, run)["results"]
    stem = f"native_rollout_{Path(checkpoint).stem}"
    report_path = output / f"{stem}.json"
    prediction_path = output / f"{stem}.npz"
    fresh(report_path)
    fresh(prediction_path)
    data_arrays, metadata = load_native(data)
    dev = device(devname)
    model, saved = load_model(checkpoint, dev)
    if (
        saved.get("portable_metadata", {}).get("native_sha256")
        != metadata["native_sha256"]
    ):
        raise ValueError(
            "A native checkpoint bound to these prepared data is required."
        )
    if "log_masses" not in saved["state_dict"] or model.cfg.get("hard_mass", False):
        raise ValueError("Frozen native rollouts require freely evolving log masses.")
    # Early portable checkpoints lack hard_mass; the first-order integrator
    # reads the switch when deciding whether to project the total mass.
    model.cfg = dict(model.cfg, hard_mass=False)
    model.requires_grad_(False)
    coordinates = data_arrays["x"]
    observed = data_arrays["observed_times"]
    times = model.observed_times.detach().cpu().numpy().astype(float)
    np.testing.assert_allclose(times, observed, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(float(model.grid[0]), times[0], rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(
        saved["initial"]["targets"], data_arrays["mass_targets"], rtol=1e-6
    )
    if model.trajectories.shape[-1] != coordinates.shape[1]:
        raise ValueError("Checkpoint and data have different coordinate dimensions.")

    train = data_arrays["train_rows"]
    initial_rows = _sample_rows(
        train[data_arrays["time"][train] == observed[0]], max_cells, seed
    )
    x0 = tensor(coordinates[initial_rows][None], dev)
    lm0 = x0.new_full(x0.shape[:2], -math.log(len(initial_rows)))
    second_order = isinstance(model, SecondOrderStitching)
    if second_order:
        u0 = model.velocity_at(x0, 0)
        if u0.shape != x0.shape or not torch.isfinite(u0).all():
            raise ValueError("Invalid second-order initial velocity field.")

    def run_at(step):
        if second_order:
            return _trace_phase(model, x0, u0, lm0, times, step)
        positions, log_masses = trace(model, x0, lm0, times, step)
        return dict(positions=positions, log_masses=log_masses)

    coarse = run_at(dtmax)
    fine = run_at(dtmax / 2)
    reference = float(data_arrays["reference_count"])
    counts = _counts(fine["log_masses"], reference)
    delta = counts - _counts(coarse["log_masses"], reference)
    refinement = dict(
        coarse_dtmax=float(dtmax),
        reported_dtmax=float(dtmax / 2),
        maximum_absolute_count_difference=float(np.abs(delta).max()),
        fine_minus_coarse_count=delta.tolist(),
    )
    for field in fine:
        difference = fine[field].astype(float) - coarse[field].astype(float)
        refinement[f"{field}_rms_difference"] = float(np.sqrt(np.mean(difference**2)))

    rng = np.random.default_rng(seed)
    bandwidth_rows = rng.choice(train, min(1000, len(train)), replace=False)
    bandwidth = max(
        float(
            np.median(pdist(coordinates[bandwidth_rows].astype(float), "sqeuclidean"))
        ),
        1e-8,
    )
    directions = rng.normal(size=(64, coordinates.shape[1]))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    evaluation = data_arrays["evaluation_rows"]
    records = []
    physical = data_arrays["time_offset"] + data_arrays["time_scale"] * observed
    for i, observed_time in enumerate(observed):
        rows = _sample_rows(
            evaluation[data_arrays["time"][evaluation] == observed_time],
            max_cells,
            seed + i,
        )
        q = softmax(fine["log_masses"][i].astype(float))
        target_count = reference * float(data_arrays["mass_targets"][i])
        signed = float(counts[i] - target_count)
        records.append(
            dict(
                model_time=float(observed_time),
                physical_time=float(physical[i]),
                evaluation_rows=rows.tolist(),
                observed_count=target_count,
                predicted_count=float(counts[i]),
                signed_count_error=signed,
                signed_relative_count_error=signed / target_count,
                absolute_relative_count_error=abs(signed) / target_count,
                maximum_weight=float(np.max(q)),
                metrics=metric_values(
                    fine["positions"][i], coordinates[rows], q, bandwidth, directions
                ),
            )
        )
    summary = dict(
        d1_plus_mape=float(
            np.mean([r["absolute_relative_count_error"] for r in records[1:]])
        ),
        d1_plus_mean_w2=float(np.mean([r["metrics"]["w2"] for r in records[1:]])),
        last_signed_relative_count_error=records[-1]["signed_relative_count_error"],
        minimum_ess=min(r["metrics"]["ess"] for r in records),
    )
    report = dict(
        status="NATIVE_FROZEN_ROLLOUT_EVALUATED",
        dynamics_order=2 if second_order else 1,
        checkpoint=str(Path(checkpoint).resolve()),
        checkpoint_sha256=digest(checkpoint),
        checkpoint_step=saved.get("step"),
        native_sha256=metadata["native_sha256"],
        device=str(dev),
        reference_count=reference,
        seed=seed,
        max_cells=max_cells,
        initial_rows=initial_rows.tolist(),
        initial_total_mass=1.0,
        initial_velocity_rule=(
            "KDE conditional mean of fitted initial node velocities"
            if second_order
            else None
        ),
        scope="Continuous no-reset real-D0 rollout; shape metrics use normalized empirical particle weights, counts use raw particle mass.",
        bandwidth_squared=bandwidth,
        summary=summary,
        refinement=refinement,
        records=records,
    )
    with np.errstate(over="raise", invalid="raise"):
        weights = np.exp(fine["log_masses"].astype(float))
    with prediction_path.open("xb") as archive:
        try:
            np.savez_compressed(
                archive,
                **fine,
                weights=weights,
                initial_rows=initial_rows,
                times=observed,
                physical_times=physical,
            )
        except Exception:
            prediction_path.unlink()
            raise
    try:
        report["predictions_sha256"] = digest(prediction_path)
        report["predictions_file"] = prediction_path.name
        serialized = json.dumps(report, indent=2, allow_nan=False) + "\n"
        with report_path.open("x") as manifest:
            try:
                manifest.write(serialized)
            except OSError:
                report_path.unlink()
                raise
    except Exception:
        prediction_path.unlink()
        raise
    return report
