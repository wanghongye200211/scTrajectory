"""Exploratory count and native-density plots for arbitrary time courses."""

import math
import numpy as np
from scipy.special import softmax
from .io import digest


def _density(points, weights, queries, covariance):
    """Evaluate a projected Gaussian mixture in bounded-memory chunks."""
    inverse = np.linalg.inv(covariance)
    normalizer = 2 * np.pi * np.sqrt(np.linalg.det(covariance))
    values = []
    for block in np.array_split(queries, max(1, math.ceil(len(queries) / 500))):
        difference = block[:, None, :] - points[None, :, :]
        quadratic = np.einsum(
            "nki,ij,nkj->nk", difference, inverse, difference, optimize=False
        )
        values.append(
            np.sum(np.exp(-0.5 * quadratic) * weights[None, :], axis=1) / normalizer
        )
    return np.concatenate(values)


def _levels(density):
    ordered = np.sort(density.ravel())[::-1]
    cumulative = np.cumsum(ordered) / ordered.sum()
    return sorted(
        {
            float(ordered[min(np.searchsorted(cumulative, mass), len(ordered) - 1)])
            for mass in (0.5, 0.9)
        }
    )


def plot_native(data, model, records, predictions, output, label):
    """Draw physical-time counts and fixed-projection density comparisons.

    The display projection is fitted to training cells only. Observed and model
    contours use the same Gaussian smoothing covariance. Quantitative metrics
    are always computed in the full input coordinate space.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update(
        {
            "font.size": 10,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    times = np.array([item["physical_time"] for item in records])
    observed = np.array([item["observed_count"] for item in records])
    fitted = np.array([item["fitted_count"] for item in records])
    blue, gray = "#397DB8", "#53565A"
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.7), layout="constrained")
    axes[0].plot(times, observed, "o-", color=gray, label="Count target")
    axes[0].plot(
        times, fitted, "s--", color=blue, mfc="white", label="Native fitted mass"
    )
    axes[0].set(
        xlabel="Physical time",
        ylabel="Count / mass proxy",
        title="Direct count reconstruction",
    )
    axes[0].legend()
    signed_error = 100 * (fitted / observed - 1)
    axes[1].bar(np.arange(len(times)), signed_error, color=blue)
    axes[1].axhline(0, color=gray, lw=0.8)
    axes[1].set(
        xlabel="Physical time",
        ylabel="Relative error (%)",
        xticks=np.arange(len(times)),
        xticklabels=[f"{time:g}" for time in times],
        title=f"Mean absolute count error: {np.mean(abs(signed_error)):.3f}%",
    )
    for extension in ("png", "pdf", "svg"):
        figure.savefig(output / f"native_{label}_counts.{extension}", dpi=180)
    plt.close(figure)

    dimensions = data["x"].shape[1]
    columns = min(4, len(records))
    if 4 < len(records) <= 6:
        columns = 3
    rows = math.ceil(len(records) / columns)
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(3.3 * columns, 2.9 * rows + 0.8),
        layout="constrained",
        squeeze=False,
    )
    bandwidth = model.bandwidth.detach().cpu().numpy()
    display = dict(
        quantitative_space="complete input coordinates", contour_mass_levels=[0.5, 0.9]
    )
    if dimensions == 1:
        minimum = float(data["x"].min()) - 3 * bandwidth[0]
        maximum = float(data["x"].max()) + 3 * bandwidth[0]
        grid = np.linspace(minimum, maximum, 300)
        for index, (axis, record) in enumerate(zip(axes.flat, records)):
            target = predictions[f"target_{index}"][:, 0]
            centers = predictions[f"centers_{index}"][:, 0]
            weights = softmax(predictions[f"logmass_{index}"].astype(float))
            kernel = lambda points: np.exp(
                -0.5 * ((grid[:, None] - points[None, :]) / bandwidth[0]) ** 2
            ) / (np.sqrt(2 * np.pi) * bandwidth[0])
            axis.plot(grid, kernel(target).mean(1), "--", color=gray)
            axis.plot(
                grid,
                np.einsum("nk,k->n", kernel(centers), weights, optimize=False),
                color=blue,
            )
            axis.set(
                title=f"Time {record['physical_time']:g}",
                xlabel="Coordinate",
                ylabel="Density",
            )
        display["projection"] = "one-dimensional coordinate; no projection"
    else:
        training = data["x"][data["train_rows"]].astype(float)
        center = training.mean(0)
        covariance = np.einsum(
            "ni,nj->ij", training - center, training - center, optimize=False
        ) / len(training)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        order = np.argsort(eigenvalues)[::-1]
        components = eigenvectors[:, order[:2]].T
        project = lambda points: np.einsum(
            "nd,kd->nk", points - center, components, optimize=False
        )
        kernel_covariance = np.einsum(
            "ki,i,li->kl", components, bandwidth**2, components, optimize=False
        )
        all_points = np.concatenate(
            [
                project(data["x"]),
                project(
                    model.trajectories.detach().cpu().numpy().reshape(-1, dimensions)
                ),
            ]
        )
        padding = np.maximum(
            0.06 * np.maximum(np.ptp(all_points, axis=0), 1.0),
            3 * np.sqrt(np.diag(kernel_covariance)),
        )
        lower, upper = all_points.min(0) - padding, all_points.max(0) + padding
        gx, gy = np.meshgrid(
            np.linspace(lower[0], upper[0], 120), np.linspace(lower[1], upper[1], 120)
        )
        grid = np.c_[gx.ravel(), gy.ravel()]
        for index, (axis, record) in enumerate(zip(axes.flat, records)):
            target = project(predictions[f"target_{index}"])
            centers = project(predictions[f"centers_{index}"])
            weights = softmax(predictions[f"logmass_{index}"].astype(float))
            target_density = _density(
                target, np.full(len(target), 1 / len(target)), grid, kernel_covariance
            ).reshape(gx.shape)
            fitted_density = _density(
                centers, weights, grid, kernel_covariance
            ).reshape(gx.shape)
            axis.scatter(
                target[:, 0],
                target[:, 1],
                s=5,
                color=gray,
                alpha=0.3,
                linewidths=0,
                rasterized=True,
            )
            axis.contour(
                gx,
                gy,
                target_density,
                levels=_levels(target_density),
                colors=gray,
                linestyles="dashed",
                linewidths=1,
            )
            axis.contour(
                gx,
                gy,
                fitted_density,
                levels=_levels(fitted_density),
                colors=blue,
                linewidths=1.2,
            )
            axis.set(
                title=f"Time {record['physical_time']:g}",
                xlabel="Display PC1",
                ylabel="Display PC2",
                xlim=(lower[0], upper[0]),
                ylim=(lower[1], upper[1]),
            )
        total_variance = float(eigenvalues.sum())
        display.update(
            projection="training-cell PCA2",
            variance_fraction=(
                float(eigenvalues[order[:2]].sum() / total_variance)
                if total_variance > 0
                else 0.0
            ),
        )
    for axis in list(axes.flat)[len(records) :]:
        axis.set_visible(False)
    figure.suptitle("Native reconstruction at all fitted times")
    figure.legend(
        handles=[
            Line2D(
                [0], [0], color=gray, ls="--", label="Evaluation cells, kernel-smoothed"
            ),
            Line2D([0], [0], color=blue, label="Fitted Gaussian mixture"),
        ],
        loc="outside lower center",
        ncol=2,
        frameon=False,
    )
    for extension in ("png", "pdf", "svg"):
        figure.savefig(output / f"native_{label}_distributions.{extension}", dpi=180)
    plt.close(figure)
    display["figures"] = {
        path.name: digest(path)
        for path in output.glob(f"native_{label}_*")
        if path.suffix in (".png", ".pdf", ".svg") and not path.name.startswith("._")
    }
    return display
