"""Evaluate the directly optimized density at every observed time point."""

import csv
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.distance import pdist
from scipy.special import logsumexp, softmax

from .io import digest, folders, fresh, load_model, source_hashes, write_json
from .native_data import load_native
from .physics.distribution_metrics import metric_values
from .physics.experimental import gaussian_mmd


def evaluate_native(
    checkpoint,
    data,
    output_root,
    run,
    samples=512,
    max_cells=512,
    seed=20261029,
    plot=True,
):
    """Evaluate a saved native checkpoint on reserved cells at the same times.

    Count reconstruction uses the integral of the Gaussian mixture, not the
    number of simulated points. W1/W2/SWD compare full-dimensional KDE draws
    with evaluation cells. Analytic RBF MMD includes kernel variance without
    Monte Carlo draws. The two-dimensional plot is a separate display layer.
    """
    if samples < 2 or max_cells < 2:
        raise ValueError("samples and max_cells must be at least two.")
    torch.set_num_threads(2)
    prepared, metadata = load_native(data)
    model, saved = load_model(checkpoint, "cpu")
    if not hasattr(model, "log_masses"):
        raise ValueError("The checkpoint has no optimized native masses.")
    bound_hash = saved.get("portable_metadata", {}).get("native_sha256")
    if bound_hash is not None and bound_hash != metadata["native_sha256"]:
        raise ValueError("Checkpoint is bound to a different prepared dataset.")
    np.testing.assert_allclose(
        model.observed_times.numpy(), prepared["observed_times"], atol=1e-6
    )
    paths = folders(output_root, run)
    label = Path(checkpoint).stem
    report_path = paths["results"] / f"native_{label}.json"
    fresh(report_path)
    coordinates = prepared["x"]
    times = prepared["time"]
    train = prepared["train_rows"]
    evaluation = prepared["evaluation_rows"]
    rng = np.random.default_rng(seed)
    bandwidth_rows = rng.choice(train, min(1000, len(train)), replace=False)
    kernel_scale = max(
        float(
            np.median(pdist(coordinates[bandwidth_rows].astype(float), "sqeuclidean"))
        ),
        1e-8,
    )
    directions = rng.normal(size=(64, coordinates.shape[1]))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    bandwidth = model.bandwidth.detach().numpy()
    records = []
    predictions = {}

    for time_index, observed_time in enumerate(prepared["observed_times"]):
        grid_index = int(torch.argmin(abs(model.grid - float(observed_time))))
        if abs(float(model.grid[grid_index]) - observed_time) > 1e-6:
            raise ValueError("The fitted time grid is missing an observed time.")
        centers = model.trajectories[grid_index].detach().numpy()
        log_masses = model.log_masses[grid_index].detach().numpy()
        pool = evaluation[times[evaluation] == observed_time]
        if len(pool) > max_cells:
            pool = np.sort(
                np.random.default_rng(seed + time_index).choice(pool, max_cells, False)
            )
        target = coordinates[pool]
        weights = softmax(log_masses.astype(float))
        counts_reference = float(prepared["reference_count"])
        fitted_count = float(
            np.exp(logsumexp(log_masses.astype(float))) * counts_reference
        )
        target_count = float(prepared["mass_targets"][time_index] * counts_reference)
        metric_draws = []
        sample_draws = []
        for draw_seed in (seed, seed + 1, seed + 2):
            draw_rng = np.random.default_rng(draw_seed)
            indices = draw_rng.choice(len(centers), samples, p=weights)
            draw = (
                centers[indices]
                + draw_rng.normal(size=(samples, centers.shape[1])) * bandwidth
            ).astype(np.float32)
            sample_draws.append(draw)
            metric_draws.append(
                metric_values(draw, target, None, kernel_scale, directions)
            )
        with torch.no_grad():
            analytic_mmd = float(
                gaussian_mmd(
                    torch.as_tensor(centers[None]),
                    torch.as_tensor(log_masses[None]),
                    torch.as_tensor(target[None]),
                    model.bandwidth,
                    kernel_scale,
                )
            )
        physical_time = float(
            prepared["time_offset"] + prepared["time_scale"] * observed_time
        )
        records.append(
            dict(
                model_time=float(observed_time),
                physical_time=physical_time,
                observed_count=target_count,
                fitted_count=fitted_count,
                relative_count_error=abs(fitted_count / target_count - 1),
                evaluation_cells=len(target),
                analytic_kde_mmd2=analytic_mmd,
                metrics={
                    key: float(np.mean([item[key] for item in metric_draws]))
                    for key in metric_draws[0]
                },
                native_ess=float(1 / np.sum(weights**2)),
                maximum_native_weight=float(weights.max()),
            )
        )
        predictions.update(
            {
                f"centers_{time_index}": centers,
                f"logmass_{time_index}": log_masses,
                f"target_{time_index}": target,
                f"target_rows_{time_index}": pool,
                f"draws_{time_index}": np.asarray(sample_draws),
            }
        )

    prediction_path = paths["results"] / f"native_{label}_predictions.npz"
    np.savez_compressed(prediction_path, **predictions)
    report = dict(
        status="NATIVE_RECONSTRUCTION_EVALUATED",
        dynamics_order=int(saved["config"].get("dynamics_order", 1)),
        checkpoint_step=saved.get("step"),
        checkpoint_sha256=digest(checkpoint),
        native_sha256=metadata["native_sha256"],
        records=records,
        mean_relative_count_error=float(
            np.mean([item["relative_count_error"] for item in records])
        ),
        maximum_relative_count_error=max(
            item["relative_count_error"] for item in records
        ),
        mean_w2=float(np.mean([item["metrics"]["w2"] for item in records])),
        mean_analytic_kde_mmd2=float(
            np.mean([item["analytic_kde_mmd2"] for item in records])
        ),
        predictions_sha256=digest(prediction_path),
        source_hashes=source_hashes(),
        time_mapping=dict(
            offset=float(prepared["time_offset"]), scale=float(prepared["time_scale"])
        ),
        reference_count=float(prepared["reference_count"]),
        scope="All observed times fitted; reserved within-time evaluation cells; native density and directly optimized mass.",
        metric_sampling=dict(
            samples_per_draw=samples, draws=3, evaluation_cap=max_cells, seed=seed
        ),
    )
    if plot:
        from .native_plot import plot_native

        report["display"] = plot_native(
            prepared, model, records, predictions, paths["figures"], label
        )
    write_json(report_path, report)
    with (paths["results"] / f"native_{label}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "time",
                "observed_count",
                "fitted_count",
                "relative_count_error",
                "w2",
                "analytic_kde_mmd2",
            ],
        )
        writer.writeheader()
        for item in records:
            writer.writerow(
                dict(
                    time=item["physical_time"],
                    observed_count=item["observed_count"],
                    fitted_count=item["fitted_count"],
                    relative_count_error=item["relative_count_error"],
                    w2=item["metrics"]["w2"],
                    analytic_kde_mmd2=item["analytic_kde_mmd2"],
                )
            )
    lines = [
        "# Native reconstruction",
        "",
        f"Checkpoint step: {saved.get('step')}. All observed times enter fitting.",
        "",
        f"Mean count error: {report['mean_relative_count_error']:.3%}; maximum: {report['maximum_relative_count_error']:.3%}.",
        "",
        "| Time | Count target | Fitted count | Relative error | KDE W2 |",
        "|---|---:|---:|---:|---:|",
    ]
    for item in records:
        lines.append(
            f"| {item['physical_time']:g} | {item['observed_count']:g} | {item['fitted_count']:.3f} | {item['relative_count_error']:.3%} | {item['metrics']['w2']:.5f} |"
        )
    (paths["results"] / f"native_{label}.md").write_text("\n".join(lines) + "\n")
    return report
