"""Prepare all-time reconstruction data with disjoint within-time cell splits.

The native workflow fits every supplied time point. Cells are partitioned into
training, checkpoint validation and final evaluation groups at each time.
Coordinates are supplied by the caller; this module does not train an encoder.
"""

from pathlib import Path

import numpy as np

from .io import arrays, digest, fresh, read_json, write_json


def check_native(data):
    """Validate coordinates, count targets, time units and all three splits."""
    coordinates = data["x"]
    times = data["time"]
    if (
        coordinates.ndim != 2
        or coordinates.shape[1] < 1
        or times.shape != (len(coordinates),)
        or not np.isfinite(coordinates).all()
        or not np.isfinite(times).all()
    ):
        raise ValueError("Expected finite x[N, d] coordinates and time[N].")

    observed_times = np.unique(times)
    if len(observed_times) < 2:
        raise ValueError("At least two observed time points are required.")
    if not np.array_equal(observed_times, data["observed_times"]):
        raise ValueError("observed_times must match the time labels.")
    if np.any(np.diff(observed_times.astype(np.float32)) <= 0):
        raise ValueError("Time points collapse in float32; rescale the input time.")

    groups = []
    for name in ("train_rows", "validation_rows", "evaluation_rows"):
        rows = data[name]
        if (
            rows.ndim != 1
            or not np.issubdtype(rows.dtype, np.integer)
            or len(rows) == 0
            or len(np.unique(rows)) != len(rows)
            or rows.min() < 0
            or rows.max() >= len(coordinates)
        ):
            raise ValueError(f"{name} must contain unique valid integer row indices.")
        if not np.array_equal(np.unique(times[rows]), observed_times):
            raise ValueError(f"Every time point must occur in {name}.")
        groups.append(rows)

    joined = np.concatenate(groups)
    if len(joined) != len(coordinates) or len(np.unique(joined)) != len(joined):
        raise ValueError(
            "The three cell splits must partition all rows without overlap."
        )
    for time in observed_times:
        if np.count_nonzero(times[groups[0]] == time) < 2:
            raise ValueError("Each time point needs at least two training cells.")

    masses = data["mass_targets"]
    scalars = np.array(
        [data["reference_count"], data["time_offset"], data["time_scale"]], dtype=float
    )
    if (
        masses.shape != observed_times.shape
        or not np.isfinite(masses).all()
        or np.any(masses <= 0)
        or not np.isfinite(scalars).all()
        or scalars[0] <= 0
        or scalars[2] <= 0
    ):
        raise ValueError("Positive finite count targets and time scale are required.")
    return data


def save_native(output, data, metadata):
    """Write an immutable prepared archive and its SHA-256 metadata."""
    output = Path(output)
    fresh(output / "native.npz")
    fresh(output / "metadata.json")
    check_native(data)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "native.npz", **data)
    write_json(
        output / "metadata.json",
        dict(metadata, native_sha256=digest(output / "native.npz")),
    )


def load_native(directory):
    """Load and hash-check a prepared native reconstruction archive."""
    directory = Path(directory)
    metadata = read_json(directory / "metadata.json")
    path = directory / "native.npz"
    if digest(path) != metadata["native_sha256"]:
        raise ValueError("Native input hash mismatch.")
    return check_native(arrays(path)), metadata


def prepare_native(
    raw,
    output,
    seed=20261029,
    validation_fraction=0.1,
    evaluation_fraction=0.1,
    model_time_span=4.0,
):
    """Prepare generic ``X``/``time`` arrays for all-time reconstruction.

    Optional ``count_times``/``counts`` give absolute count proxies. Otherwise
    the number of input cells at each time defines the count target. Supplying
    all three row-index arrays preserves an existing within-time partition.
    Physical time is mapped affinely to [0, model_time_span]; irregular gaps
    retain their relative lengths. Feature coordinates are not standardized.
    """
    raw = Path(raw)
    supplied = arrays(raw)
    coordinates = np.asarray(supplied["X"], dtype=np.float32)
    physical_times = np.asarray(supplied["time"], dtype=float)
    if (
        coordinates.ndim != 2
        or physical_times.shape != (len(coordinates),)
        or not np.isfinite(coordinates).all()
        or not np.isfinite(physical_times).all()
    ):
        raise ValueError("Expected finite X[N, d] and time[N].")
    observed = np.unique(physical_times)
    if len(observed) < 2 or not np.isfinite(model_time_span) or model_time_span <= 0:
        raise ValueError("Need at least two times and a positive model_time_span.")
    if not (
        0 < validation_fraction < 1
        and 0 < evaluation_fraction < 1
        and validation_fraction + evaluation_fraction < 1
    ):
        raise ValueError(
            "Validation/evaluation fractions must be positive and sum below one."
        )

    split_names = ("train_rows", "validation_rows", "evaluation_rows")
    present = [name in supplied for name in split_names]
    if any(present) and not all(present):
        raise ValueError("Supply all three row-index arrays together.")
    if all(present):
        splits = {name: supplied[name] for name in split_names}
    else:
        rng = np.random.default_rng(seed)
        pieces = {name: [] for name in split_names}
        for time in observed:
            rows = rng.permutation(np.flatnonzero(physical_times == time))
            if len(rows) < 4:
                raise ValueError(
                    "Each time needs two training cells plus validation and evaluation cells."
                )
            n_validation = max(1, round(len(rows) * validation_fraction))
            n_evaluation = max(1, round(len(rows) * evaluation_fraction))
            if n_validation + n_evaluation > len(rows) - 2:
                raise ValueError("Split fractions leave fewer than two training cells.")
            pieces["validation_rows"].extend(rows[:n_validation])
            pieces["evaluation_rows"].extend(
                rows[n_validation : n_validation + n_evaluation]
            )
            pieces["train_rows"].extend(rows[n_validation + n_evaluation :])
        splits = {
            name: np.asarray(rows, dtype=np.int64) for name, rows in pieces.items()
        }

    if ("counts" in supplied) != ("count_times" in supplied):
        raise ValueError("count_times and counts must be supplied together.")
    if "counts" in supplied:
        count_times = np.asarray(supplied["count_times"], dtype=float)
        counts = np.asarray(supplied["counts"], dtype=float)
        if count_times.ndim != 1 or counts.shape != count_times.shape:
            raise ValueError("count_times and counts must be matching vectors.")
        if len(np.unique(count_times)) != len(count_times) or not np.array_equal(
            np.sort(count_times), observed
        ):
            raise ValueError("Supply exactly one count for every observed time.")
        counts = np.array(
            [counts[np.flatnonzero(count_times == time)[0]] for time in observed]
        )
    else:
        counts = np.array(
            [np.count_nonzero(physical_times == time) for time in observed], dtype=float
        )
    if not np.isfinite(counts).all() or np.any(counts <= 0):
        raise ValueError("Counts must be finite and strictly positive.")

    offset = float(observed[0])
    scale = float((observed[-1] - offset) / model_time_span)
    times = (physical_times - offset) / scale
    data = dict(
        x=coordinates,
        time=times,
        observed_times=np.unique(times),
        mass_targets=counts / counts[0],
        reference_count=np.array(counts[0]),
        time_offset=np.array(offset),
        time_scale=np.array(scale),
        **splits,
    )
    save_native(
        output,
        data,
        dict(
            mode="all_time_native_reconstruction",
            source_sha256=digest(raw),
            seed=seed,
            count_scope=(
                "supplied count proxies"
                if "counts" in supplied
                else "input captured-cell counts"
            ),
            selection="within-time validation cells; evaluation cells reserved until after fitting",
        ),
    )


def import_native_axis(axis_directory, output):
    """Import a sealed all-time research axis, preserving coordinates and splits.

    Expected keys: z, model_time, original_time, full_train_rows,
    full_validation_rows, and evaluation_rows. A manifest with sha256 and
    observed_counts is required. No source machine path is embedded in output.
    """
    source = Path(axis_directory)
    metadata = read_json(source / "shared_axis_manifest.json")
    if digest(source / "shared_axis.npz") != metadata["sha256"]:
        raise ValueError("Source axis hash mismatch.")
    original = arrays(source / "shared_axis.npz")
    times = original["model_time"].astype(float)
    physical = original["original_time"].astype(float)
    first, last = int(times.argmin()), int(times.argmax())
    scale = float((physical[last] - physical[first]) / (times[last] - times[first]))
    offset = float(physical[first] - scale * times[first])
    np.testing.assert_allclose(physical, offset + scale * times, rtol=1e-7, atol=1e-7)
    observed = np.unique(times)
    counts = np.array(
        [metadata["observed_counts"][str(float(t))] for t in observed], dtype=float
    )
    data = dict(
        x=original["z"],
        time=times,
        observed_times=observed,
        train_rows=original["full_train_rows"],
        validation_rows=original["full_validation_rows"],
        evaluation_rows=original["evaluation_rows"],
        mass_targets=counts / counts[0],
        reference_count=np.array(counts[0]),
        time_offset=np.array(offset),
        time_scale=np.array(scale),
    )
    save_native(
        output,
        data,
        dict(
            mode="all_time_native_reconstruction",
            source_axis_sha256=metadata["sha256"],
            preparation="identity import; existing splits retained",
        ),
    )
