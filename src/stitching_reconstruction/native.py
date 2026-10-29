"""Jointly fit a native density path, free particle masses and structured fields.

This is the direct-reconstruction workflow. Checkpoint selection measures the
optimized Gaussian mixture and its total mass at observed times. It does not
integrate the learned field to obtain the reconstruction or selection score.
"""

from pathlib import Path
import json
import shutil
import time

import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist
from scipy.special import logsumexp, softmax
from scipy.stats import wasserstein_distance

from .io import (
    device,
    digest,
    environment,
    folders,
    fresh,
    source_hashes,
    synchronize,
    tensor,
    write_json,
)
from .native_data import load_native
from .physics.experimental import FlexibleStitching, configuration, loss
from .train import initialize


def make_model(initial, config, seed):
    """Create the free-mass model with deterministic field initialization.

    Each scalar network has its own seed, so adding an unrelated field does
    not change the starting parameters of the potential or growth network.
    """
    torch.manual_seed(seed)
    model = FlexibleStitching(
        initial["x"],
        initial["lm"],
        initial["grid"],
        initial["bw"],
        initial["obs"],
        initial["targets"],
        config,
    )
    for offset, name in enumerate(("potential", "growth", "interaction", "velocity")):
        network = getattr(model, name)
        if network is None:
            continue
        torch.manual_seed(seed + offset)
        for layer in network.layers:
            layer.reset_parameters()
        torch.nn.init.zeros_(network.layers[-1].weight)
        torch.nn.init.zeros_(network.layers[-1].bias)
    return model


def native_validation(
    model,
    observed_indices,
    validation_pools,
    coordinates,
    mass_targets,
    normal_noise,
    uniforms,
    directions,
    mass_selection_weight=0.1,
):
    """Score the fitted Gaussian mixture on unused within-time validation cells.

    Fixed random numbers sample the full mixture, including kernel variance.
    Shape is scored by sliced W1; total mass is scored by absolute log error.
    The returned values are not independent-rollout errors.
    """
    centers = model.trajectories.detach().cpu().numpy()
    log_masses = model.log_masses.detach().cpu().numpy()
    bandwidth = model.bandwidth.detach().cpu().numpy()
    shape_errors = []
    mass_errors = []
    for index, pool, target_mass in zip(
        observed_indices, validation_pools, mass_targets
    ):
        probabilities = softmax(log_masses[index])
        choices = np.searchsorted(np.cumsum(probabilities), uniforms)
        choices = choices.clip(0, len(probabilities) - 1)
        samples = centers[index, choices] + normal_noise * bandwidth
        target = coordinates[pool]
        projected_errors = [
            wasserstein_distance(
                np.einsum("nd,d->n", samples, direction, optimize=False),
                np.einsum("nd,d->n", target, direction, optimize=False),
            )
            for direction in directions
        ]
        shape_errors.append(float(np.mean(projected_errors)))
        mass_errors.append(
            float(abs(logsumexp(log_masses[index]) - np.log(target_mass)))
        )
    shape_error = float(np.mean(shape_errors))
    mass_error = float(np.mean(mass_errors))
    effective_sizes = 1 / np.sum(softmax(log_masses, axis=1) ** 2, axis=1)
    return dict(
        native_swd=shape_error,
        native_logmass_mae=mass_error,
        selection_score=shape_error + mass_selection_weight * mass_error,
        native_minimum_ess=float(effective_sizes.min()),
    )


def fit_native(
    data,
    output_root,
    run,
    steps=12000,
    particles=96,
    nodes=33,
    seed=20261029,
    devname="mps",
    config_path=None,
):
    """Fit all observed times and save selected/final checkpoints separately.

    Parameters are optimized jointly: particle positions, log masses, scalar
    potential, symmetric interaction, entropy coefficient and local growth.
    The fixed-bandwidth KDE, residual loss and mass penalty are shared with
    the core Stitching implementation. ``config_path`` overrides documented
    loss weights and minibatch sizes; it never changes the selection endpoint.
    """
    if steps < 1 or particles < 2 or nodes < 2:
        raise ValueError("steps >= 1, particles >= 2 and nodes >= 2 are required.")
    dev = device(devname)
    prepared, metadata = load_native(data)
    paths = folders(output_root, run)
    fresh(paths["results"] / "protocol.json")
    fresh(paths["models"] / "selected.pt")

    config = configuration("fixed")
    config.update(checkpoint_every=500, selection_mass_weight=0.1)
    if config_path:
        from .io import read_json

        overrides = read_json(config_path)
        allowed = {
            "mass_weight",
            "velocity_weight",
            "growth_residual_weight",
            "growth_penalty",
            "growth_variance_penalty",
            "residual_floor",
            "residual_alpha",
            "support_weight",
            "ess_weight",
            "ess_fraction",
            "checkpoint_every",
            "interval_batch",
            "data_batch_per_time",
            "selection_mass_weight",
        }
        if not set(overrides) <= allowed:
            raise ValueError(
                f"Unsupported native config keys: {set(overrides) - allowed}"
            )
        for name, value in overrides.items():
            if (
                not isinstance(value, (float, int))
                or not np.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"Expected a nonnegative finite value for {name}.")
        config.update(overrides)
    for name in ("checkpoint_every", "interval_batch", "data_batch_per_time"):
        if config[name] < 1 or int(config[name]) != config[name]:
            raise ValueError(f"{name} must be a positive integer.")
        config[name] = int(config[name])
    if not (
        0 <= config["residual_floor"] <= 1
        and 0 <= config["residual_alpha"] <= 1
        and 0 < config["ess_fraction"] <= 1
    ):
        raise ValueError(
            "Residual fractions or ESS fraction are outside their valid range."
        )
    config.update(
        model_family="native_stitching",
        hard_mass=False,
        seed=seed,
        steps=steps,
        device=str(dev),
        dtype="float32",
        fallback=False,
        learning_rate=0.003,
        selection="native validation KDE SWD + selection_mass_weight * absolute logmass error",
    )

    start_initialization = time.monotonic()
    initial, _ = initialize(prepared, particles, nodes, seed)
    model = make_model(initial, config, seed).to(dev)
    coordinates = prepared["x"]
    times = prepared["time"]
    observed = initial["obs"]
    targets = initial["targets"]
    train_rows = prepared["train_rows"]
    train_pools = [train_rows[times[train_rows] == time] for time in observed]
    validation_rows = prepared["validation_rows"]
    validation_pools = [
        validation_rows[times[validation_rows] == time] for time in observed
    ]

    # Support safeguards use only training cells at the corresponding time.
    support_points = np.zeros(
        (len(observed), max(map(len, train_pools)), coordinates.shape[1]), np.float32
    )
    support_mask = np.zeros(support_points.shape[:2], dtype=bool)
    support_radii = []
    for index, pool in enumerate(train_pools):
        support_points[index, : len(pool)] = coordinates[pool]
        support_mask[index, : len(pool)] = True
        neighbor_distances = cKDTree(coordinates[pool]).query(coordinates[pool], k=2)[
            0
        ][:, 1]
        support_radii.append(
            max(
                float(np.quantile(neighbor_distances, 0.95)),
                float(np.linalg.norm(initial["bw"])),
            )
        )
    support = (tensor(support_points, dev), torch.as_tensor(support_mask, device=dev))
    radius = tensor(support_radii, dev)
    observed_indices = np.array(
        [np.argmin(abs(initial["grid"] - time)) for time in observed]
    )
    np.testing.assert_allclose(initial["grid"][observed_indices], observed, atol=1e-6)
    observed_tensor = torch.as_tensor(observed_indices, device=dev)
    target_tensor = tensor(targets, dev)
    bandwidth_rows = np.random.default_rng(20260930).choice(
        train_rows, min(1000, len(train_rows)), False
    )
    kernel_scale = max(
        float(
            np.median(pdist(coordinates[bandwidth_rows].astype(float), "sqeuclidean"))
        ),
        1e-8,
    )

    protocol = dict(
        mode="all_time_native_reconstruction",
        config=config,
        native_sha256=metadata["native_sha256"],
        source_hashes=source_hashes(),
        environment=environment(),
        observed_model_times=observed.tolist(),
        mass_targets=targets.tolist(),
        parameter_counts={
            name: parameter.numel() for name, parameter in model.named_parameters()
        },
        selection=config["selection"],
        mmd_bandwidth_squared=kernel_scale,
        evaluation_scope="Final evaluation cells are not read by the fitting or selection objective.",
    )
    write_json(paths["results"] / "protocol.json", protocol)
    shutil.copytree(
        Path(__file__).parent,
        paths["models"] / "source" / "stitching_reconstruction",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    np.savez_compressed(paths["models"] / "initial.npz", **initial)
    validation_rng = np.random.default_rng(20261005 + 999)
    normal_noise = validation_rng.normal(size=(512, coordinates.shape[1]))
    uniforms = validation_rng.random(512)
    directions = np.random.default_rng(20261005).normal(size=(64, coordinates.shape[1]))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)

    def validate():
        return native_validation(
            model,
            observed_indices,
            validation_pools,
            coordinates,
            targets,
            normal_noise,
            uniforms,
            directions,
            config["selection_mass_weight"],
        )

    def save(name, step):
        torch.save(
            dict(
                state_dict={
                    key: value.detach().cpu()
                    for key, value in model.state_dict().items()
                },
                initial=initial,
                config=config,
                step=step,
                portable_metadata=dict(native_sha256=metadata["native_sha256"]),
            ),
            paths["models"] / name,
        )

    def log(record):
        line = json.dumps(record, allow_nan=False)
        with (paths["logs"] / "training.jsonl").open("a") as stream:
            stream.write(line + "\n")
        print(line, flush=True)

    initialization_seconds = time.monotonic() - start_initialization
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, steps, eta_min=0.00015
    )
    rng = np.random.default_rng(seed + 100)
    synchronize(dev)
    start_training = time.monotonic()
    validation = validate()
    best_score = validation["selection_score"]
    best_step = 0
    save("selected.pt", 0)
    log(dict(step=0, **validation))
    for step in range(1, steps + 1):
        batch_size = config["data_batch_per_time"]
        batch = np.stack(
            [
                coordinates[rng.choice(pool, batch_size, len(pool) < batch_size)]
                for pool in train_pools
            ]
        )
        interval_count = min(config["interval_batch"], len(initial["grid"]) - 1)
        intervals = rng.choice(len(initial["grid"]) - 1, interval_count, False)
        noise = rng.normal(size=(interval_count, *initial["x"].shape[1:])).astype(
            np.float32
        )
        optimizer.zero_grad(set_to_none=True)
        objective, terms = loss(
            model,
            observed_tensor,
            tensor(batch, dev),
            target_tensor,
            torch.as_tensor(intervals, device=dev),
            tensor(noise, dev),
            config,
            support,
            radius,
            kernel_scale,
        )
        if not torch.isfinite(objective):
            raise FloatingPointError(f"Nonfinite objective at step {step}.")
        objective.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 10.0, error_if_nonfinite=True
        )
        optimizer.step()
        schedule.step()
        if step == 1 or step % config["checkpoint_every"] == 0 or step == steps:
            validation = validate()
            log(
                dict(
                    step=step,
                    loss=float(objective.detach()),
                    gradient_norm=float(gradient_norm),
                    **{name: float(value.detach()) for name, value in terms.items()},
                    **validation,
                )
            )
            if validation["selection_score"] < best_score:
                best_score = validation["selection_score"]
                best_step = step
                save("selected.pt", step)

    save("final.pt", steps)
    synchronize(dev)
    report = dict(
        status="TRAINING_COMPLETE",
        mode="all_time_native_reconstruction",
        selected_step=best_step,
        final_step=steps,
        selection_score=best_score,
        selected_checkpoint=str(paths["models"] / "selected.pt"),
        final_checkpoint=str(paths["models"] / "final.pt"),
        checkpoint_sha256=digest(paths["models"] / "selected.pt"),
        final_checkpoint_sha256=digest(paths["models"] / "final.pt"),
        native_sha256=metadata["native_sha256"],
        device=str(dev),
        fallback=False,
        training_wall_seconds=time.monotonic() - start_training,
        initialization_seconds=initialization_seconds,
    )
    write_json(paths["results"] / "training.json", report)
    return report
