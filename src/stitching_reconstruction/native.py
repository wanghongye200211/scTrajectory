"""Jointly fit a native density path, free particle masses and structured fields.

This is the direct-reconstruction workflow. Checkpoint selection measures the
optimized Gaussian mixture and its total mass at observed times. During
training, an optional auxiliary supervises mass from the integrated field.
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
from .physics.mass_control import integrate
from .physics.second_order import SecondOrderStitching, integrate_phase
from .train import initialize


THREE_INTERVAL_MASS_MODES = ("terminal", "all_endpoints", "reset_endpoints")


def make_model(initial, config, seed):
    """Create the free-mass model with deterministic field initialization.

    Each scalar network has its own seed, so adding an unrelated field does
    not change the starting parameters of the potential or growth network.
    """
    torch.manual_seed(seed)
    model_type = (
        SecondOrderStitching
        if config.get("dynamics_order", 1) == 2
        else FlexibleStitching
    )
    model = model_type(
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


def _inverse_endpoint_exposure(observation_count, horizon):
    """Weight follow-up observations equally in expectation over window starts."""
    window_count = observation_count - horizon
    appearances = np.convolve(np.ones(window_count), np.ones(horizon))
    return window_count / ((observation_count - 1) * appearances)


def mass_rollout_loss(
    model,
    observed_indices,
    start,
    horizon,
    steps_per_interval,
    *,
    mode="terminal",
    endpoint_weights=None,
):
    """Score rollout log-mass at the terminal or all observed endpoints."""
    if mode not in THREE_INTERVAL_MASS_MODES:
        raise ValueError(f"Unknown mass rollout mode: {mode!r}")
    grid_index = observed_indices[start]
    positions = model.trajectories[grid_index : grid_index + 1].detach()
    log_masses = model.log_masses[grid_index : grid_index + 1].detach()
    velocity = None
    if isinstance(model, SecondOrderStitching):
        velocity = model.node_velocities[grid_index : grid_index + 1].detach()
    end = start + horizon
    errors = []
    for interval in range(start, end):
        if mode == "reset_endpoints" and interval > start:
            grid_index = observed_indices[interval]
            positions = model.trajectories[grid_index : grid_index + 1].detach()
            log_masses = model.log_masses[grid_index : grid_index + 1].detach()
            if velocity is not None:
                velocity = model.node_velocities[grid_index : grid_index + 1].detach()
        t0 = model.observed_times[interval : interval + 1]
        t1 = model.observed_times[interval + 1 : interval + 2]
        if velocity is None:
            positions, log_masses = integrate(
                model, positions, log_masses, t0, t1, steps_per_interval
            )
        else:
            positions, velocity, log_masses = integrate_phase(
                model, positions, velocity, log_masses, t0, t1, steps_per_interval
            )
        if mode != "terminal":
            log_total = torch.logsumexp(log_masses, dim=-1)
            errors.append((log_total[0] - model.count_logmass[interval + 1]).square())
    if mode != "terminal":
        errors = torch.stack(errors)
        if endpoint_weights is None:
            endpoint_weights = errors.new_tensor(
                _inverse_endpoint_exposure(len(model.observed_times), horizon)
            )
        return (endpoint_weights[start:end] * errors).sum()
    log_total = torch.logsumexp(log_masses, dim=-1)
    return (log_total[0] - model.count_logmass[end]).square()


def _restore_warm_start(model, path, initial, native_sha256):
    path = Path(path).expanduser().resolve(strict=True)
    saved = torch.load(path, map_location="cpu", weights_only=False)
    bound_hash = saved.get("portable_metadata", {}).get("native_sha256")
    if bound_hash != native_sha256:
        raise ValueError("Warm-start checkpoint is not bound to these prepared data.")
    model_keys = (
        "model_family",
        "hard_mass",
        "learn_bandwidth",
        "growth_mode",
        "interaction",
        "direct",
    )
    if any(saved["config"].get(key) != model.cfg[key] for key in model_keys):
        raise ValueError("Warm-start checkpoint uses an incompatible native model.")
    if saved["config"].get("dynamics_order", 1) != model.cfg.get("dynamics_order", 1):
        raise ValueError("Warm-start checkpoint uses a different dynamics order.")
    for key in ("grid", "obs", "targets"):
        if not np.array_equal(saved["initial"][key], initial[key]):
            raise ValueError(f"Warm-start checkpoint has incompatible {key}.")
    weights = saved["state_dict"]
    for name in ("grid", "observed_times", "count_logmass", "initial_bandwidth"):
        if name not in weights or not torch.equal(weights[name], getattr(model, name)):
            raise ValueError(f"Warm-start checkpoint has incompatible {name}.")
    try:
        model.load_state_dict(weights, strict=True)
    except RuntimeError as exc:
        raise ValueError(
            "Warm-start checkpoint tensors do not match the requested model and particle count."
        ) from exc
    initial["x"] = model.trajectories.detach().numpy().copy()
    initial["lm"] = model.log_masses.detach().numpy().copy()
    return dict(
        source_checkpoint=str(path),
        source_checkpoint_sha256=digest(path),
        source_step=saved["step"],
        native_sha256=native_sha256,
        optimizer_reset=True,
        scheduler_reset=True,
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
    start_checkpoint=None,
):
    """Fit all observed times and save selected/final checkpoints separately.

    Parameters are optimized jointly: particle positions, log masses, scalar
    potential, symmetric interaction, entropy coefficient and local growth.
    The fixed-bandwidth KDE, residual loss and mass penalty are shared with
    the core Stitching implementation. ``config_path`` can enable mass rollout
    losses with one- or three-interval horizons. Checkpoint selection
    continues to use the directly reconstructed mixture. ``start_checkpoint``
    initializes the model from a compatible portable checkpoint with a fresh
    optimizer and scheduler.
    """
    if steps < 1 or particles < 2 or nodes < 2:
        raise ValueError("steps >= 1, particles >= 2 and nodes >= 2 are required.")
    dev = device(devname)
    prepared, metadata = load_native(data)
    paths = folders(output_root, run)
    fresh(paths["results"] / "protocol.json")
    fresh(paths["models"] / "selected.pt")

    config = configuration("fixed")
    config.update(
        checkpoint_every=500,
        selection_mass_weight=0.1,
        rollout_mass_weight_1=0.0,
        rollout_mass_weight_3=0.0,
        rollout_mass_every=4,
        rollout_mass_steps=4,
    )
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
            "rollout_mass_weight_1",
            "rollout_mass_weight_3",
            "rollout_mass_every",
            "rollout_mass_steps",
            "rollout_mass_three_mode",
            "dynamics_order",
            "damping",
            "acceleration_weight",
        }
        if not set(overrides) <= allowed:
            raise ValueError(
                f"Unsupported native config keys: {set(overrides) - allowed}"
            )
        for name, value in overrides.items():
            if name == "rollout_mass_three_mode":
                if value not in THREE_INTERVAL_MASS_MODES:
                    raise ValueError(
                        f"{name} must be one of {', '.join(THREE_INTERVAL_MASS_MODES)}."
                    )
                continue
            if (
                not isinstance(value, (float, int))
                or not np.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"Expected a nonnegative finite value for {name}.")
        config.update(overrides)
    order = config.get("dynamics_order", 1)
    if isinstance(order, bool) or order not in (1, 2):
        raise ValueError("dynamics_order must be 1 or 2.")
    if order == 2:
        config.setdefault("damping", 1.0)
        config.setdefault("acceleration_weight", 1.0)
        if config["acceleration_weight"] <= 0 or config["velocity_weight"] <= 0:
            raise ValueError(
                "Second-order kinematic and acceleration weights must be positive."
            )
    elif "damping" in config or "acceleration_weight" in config:
        raise ValueError("damping and acceleration_weight require dynamics_order 2.")
    three_interval_mode = config.get("rollout_mass_three_mode", "terminal")
    for name in (
        "checkpoint_every",
        "interval_batch",
        "data_batch_per_time",
        "rollout_mass_every",
        "rollout_mass_steps",
    ):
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
    rollout_weights = {
        horizon: config[f"rollout_mass_weight_{horizon}"]
        for horizon in (1, 3)
        if config[f"rollout_mass_weight_{horizon}"] > 0
    }
    for horizon in rollout_weights:
        if len(prepared["observed_times"]) <= horizon:
            raise ValueError(
                f"rollout_mass_weight_{horizon} requires at least "
                f"{horizon + 1} observed times."
            )
    if rollout_weights and steps < config["rollout_mass_every"]:
        raise ValueError("Enabled mass rollout cadence exceeds the training steps.")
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
    model = make_model(initial, config, seed)
    warm_start = None
    if start_checkpoint is not None:
        warm_start = _restore_warm_start(
            model, start_checkpoint, initial, metadata["native_sha256"]
        )
    model.to(dev)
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
        dynamics_order=int(order),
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
    if warm_start is not None:
        protocol["warm_start"] = warm_start
    endpoint_weights = None
    if rollout_weights:
        start_state = (
            "positions, velocities, and log masses"
            if order == 2
            else "positions and log masses"
        )
        protocol["rollout_mass"] = dict(
            horizons=list(rollout_weights),
            loss="Squared terminal log-total error versus the prepared count target",
            initial_state=f"Detached fitted {start_state} at the starting observation",
            start_sampling="Uniform over valid starts, separate RNG per horizon seeded by [seed, 101, horizon]",
        )
        if 3 in rollout_weights and three_interval_mode != "terminal":
            weights = _inverse_endpoint_exposure(len(observed), 3)
            endpoint_weights = tensor(weights, dev)
            protocol["rollout_mass"].update(
                loss="Squared log-total error versus the prepared count target at each scored endpoint",
                three_interval_mode=three_interval_mode,
                three_interval_reduction="Inverse appearance weights give each follow-up observation equal weight in expectation",
                three_interval_endpoint_weights=weights.tolist(),
            )
            if three_interval_mode == "reset_endpoints":
                protocol["rollout_mass"][
                    "initial_state"
                ] = f"Detached fitted {start_state} at each interval start"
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
    rollout_rng = {
        horizon: np.random.default_rng([seed, 101, horizon])
        for horizon in rollout_weights
    }
    rollout_totals = {
        horizon: torch.zeros((), device=dev) for horizon in rollout_weights
    }
    rollout_samples = 0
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
        if rollout_weights and step % config["rollout_mass_every"] == 0:
            for horizon, weight in rollout_weights.items():
                start = int(rollout_rng[horizon].integers(len(observed) - horizon))
                term = mass_rollout_loss(
                    model,
                    observed_indices,
                    start,
                    horizon,
                    config["rollout_mass_steps"],
                    mode=three_interval_mode if horizon == 3 else "terminal",
                    endpoint_weights=endpoint_weights if horizon == 3 else None,
                )
                objective = objective + weight * term
                rollout_totals[horizon] += term.detach()
            rollout_samples += 1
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
            rollout_log = {}
            if rollout_samples:
                rollout_log["rollout_mass_samples"] = rollout_samples
                for horizon, total in rollout_totals.items():
                    rollout_log[f"rollout_mass_loss_{horizon}"] = float(
                        total / rollout_samples
                    )
                    total.zero_()
                rollout_samples = 0
            log(
                dict(
                    step=step,
                    loss=float(objective.detach()),
                    gradient_norm=float(gradient_norm),
                    **{name: float(value.detach()) for name, value in terms.items()},
                    **rollout_log,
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
        dynamics_order=int(order),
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
    if warm_start is not None:
        report["warm_start"] = warm_start
    write_json(paths["results"] / "training.json", report)
    return report
