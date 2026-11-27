"""Dataset-independent contracts for direct density/count reconstruction."""

import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
for name in ("KEOPS_CACHE_FOLDER", "XDG_CACHE_HOME", "MPLCONFIGDIR"):
    os.environ.setdefault(
        name, str(Path(tempfile.gettempdir()) / "sctrajectory_native_tests" / name)
    )

import numpy as np
import torch
from stitching_reconstruction.io import digest, load_model, read_json
from stitching_reconstruction.native import (
    _inverse_endpoint_exposure,
    fit_native,
    make_model,
    mass_rollout_loss,
    native_validation,
)
from stitching_reconstruction.native_data import (
    check_native,
    load_native,
    prepare_native,
)
from stitching_reconstruction.native_evaluate import evaluate_native
from stitching_reconstruction.physics.experimental import configuration
from stitching_reconstruction.physics.mass_control import integrate
from stitching_reconstruction.train import initialize

torch.set_num_threads(2)


class NativeContracts(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def prepare(self, dimensions=3, counts=None, times=(2.0, 3.5, 9.0)):
        generator = np.random.default_rng(18)
        physical_time = np.repeat(times, 16)
        coordinates = generator.normal(size=(len(physical_time), dimensions)).astype(
            np.float32
        )
        coordinates += physical_time[:, None].astype(np.float32) * 0.1
        raw = dict(X=coordinates, time=physical_time)
        if counts is not None:
            raw.update(count_times=np.array(times), counts=np.asarray(counts))
        np.savez(self.root / "input.npz", **raw)
        prepare_native(self.root / "input.npz", self.root / "data", seed=19)
        return load_native(self.root / "data")[0]

    def test_arbitrary_dimension_and_irregular_physical_times(self):
        data = self.prepare(dimensions=7)
        np.testing.assert_allclose(data["observed_times"], [0.0, 6 / 7, 4.0])
        physical = data["time_offset"] + data["time_scale"] * data["time"]
        np.testing.assert_allclose(physical, np.repeat([2.0, 3.5, 9.0], 16))
        self.assertEqual(data["x"].shape, (48, 7))
        self.assertEqual(
            len(
                np.unique(
                    np.r_[
                        data["train_rows"],
                        data["validation_rows"],
                        data["evaluation_rows"],
                    ]
                )
            ),
            48,
        )

    def test_external_counts_are_not_replaced_by_sample_sizes(self):
        data = self.prepare(counts=[100.0, 250.0, 80.0])
        np.testing.assert_allclose(data["mass_targets"], [1.0, 2.5, 0.8])
        self.assertEqual(float(data["reference_count"]), 100.0)

    def test_overlapping_splits_rejected(self):
        data = self.prepare()
        broken = dict(data, evaluation_rows=data["validation_rows"].copy())
        with self.assertRaises(ValueError):
            check_native(broken)

    def test_supplied_partition_preserved(self):
        data = self.prepare()
        supplied = dict(X=data["x"], time=data["time"])
        for name in ("train_rows", "validation_rows", "evaluation_rows"):
            supplied[name] = data[name]
        np.savez(self.root / "partitioned.npz", **supplied)
        prepare_native(self.root / "partitioned.npz", self.root / "second")
        second, _ = load_native(self.root / "second")
        for name in ("train_rows", "validation_rows", "evaluation_rows"):
            np.testing.assert_array_equal(data[name], second[name])

    def test_native_selection_never_calls_the_learned_field(self):
        data = self.prepare(counts=[20.0, 50.0, 30.0])
        initial, _ = initialize(data, 8, 5, 9)
        model = make_model(initial, configuration("fixed"), 9)
        observed_indices = [
            int(np.argmin(abs(initial["grid"] - time))) for time in initial["obs"]
        ]
        pools = [
            data["validation_rows"][data["time"][data["validation_rows"]] == time]
            for time in initial["obs"]
        ]
        generator = np.random.default_rng(13)
        with patch.object(
            model,
            "field",
            side_effect=AssertionError("Rollout must not select native checkpoints"),
        ):
            scores = native_validation(
                model,
                observed_indices,
                pools,
                data["x"],
                initial["targets"],
                generator.normal(size=(32, 3)),
                generator.random(32),
                np.eye(3),
            )
        self.assertTrue(np.isfinite(scores["selection_score"]))
        self.assertLess(scores["native_logmass_mae"], 1e-6)

    def test_free_mass_checkpoint_roundtrip_and_density_integral(self):
        data = self.prepare()
        initial, _ = initialize(data, 8, 5, 9)
        config = configuration("fixed")
        config["model_family"] = "native_stitching"
        model = make_model(initial, config, 9)
        with torch.no_grad():
            model.log_masses[0].fill_(np.log(3 / 8))
        path = self.root / "checkpoint.pt"
        torch.save(
            dict(state_dict=model.state_dict(), initial=initial, config=config, step=0),
            path,
        )
        restored, _ = load_model(path, "cpu")
        self.assertAlmostEqual(
            float(restored.log_masses[0].detach().exp().sum()), 3.0, places=6
        )
        for key, tensor in model.state_dict().items():
            torch.testing.assert_close(
                tensor, restored.state_dict()[key], rtol=0, atol=0
            )

    def test_complete_cpu_training_and_reserved_cell_evaluation(self):
        self.prepare(dimensions=1)
        with patch(
            "stitching_reconstruction.native.mass_rollout_loss",
            side_effect=AssertionError("Disabled mass rollout must not integrate."),
        ):
            training = fit_native(
                self.root / "data",
                self.root / "output",
                "small",
                steps=3,
                particles=8,
                nodes=5,
                seed=21,
                devname="cpu",
            )
        self.assertEqual(training["mode"], "all_time_native_reconstruction")
        report = evaluate_native(
            training["selected_checkpoint"],
            self.root / "data",
            self.root / "output",
            "small",
            samples=16,
            max_cells=16,
            plot=False,
        )
        self.assertEqual(len(report["records"]), 3)
        self.assertTrue(np.isfinite(report["mean_w2"]))
        self.assertEqual(
            [item["physical_time"] for item in report["records"]], [2.0, 3.5, 9.0]
        )
        protocol = read_json(self.root / "output/results/small/protocol.json")
        self.assertIn("native validation", protocol["selection"])

    def test_warm_start_restores_fitted_weights_and_checks_data_and_grid(self):
        self.prepare(dimensions=1)
        data_dir = self.root / "data"
        output = self.root / "output"
        source = fit_native(data_dir, output, "source", 2, 8, 5, 21, "cpu")
        path = Path(source["final_checkpoint"])
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        with patch(
            "stitching_reconstruction.native.native_validation",
            side_effect=[dict(selection_score=0.0), dict(selection_score=1.0)],
        ):
            branch = fit_native(
                data_dir, output, "branch", 1, 8, 5, 22, "cpu", start_checkpoint=path
            )
        restored = torch.load(
            branch["selected_checkpoint"], map_location="cpu", weights_only=False
        )
        self.assertEqual(branch["selected_step"], 0)
        for key, value in checkpoint["state_dict"].items():
            torch.testing.assert_close(restored["state_dict"][key], value, rtol=0, atol=0)
        np.testing.assert_array_equal(
            restored["initial"]["x"], checkpoint["state_dict"]["trajectories"].numpy()
        )
        np.testing.assert_array_equal(
            restored["initial"]["lm"], checkpoint["state_dict"]["log_masses"].numpy()
        )
        provenance = branch["warm_start"]
        self.assertEqual(provenance["source_checkpoint_sha256"], digest(path))
        self.assertEqual(provenance["source_step"], 2)
        self.assertTrue(provenance["optimizer_reset"])
        self.assertTrue(provenance["scheduler_reset"])
        protocol = read_json(output / "results/branch/protocol.json")
        self.assertEqual(protocol["warm_start"], provenance)
        with self.assertRaisesRegex(ValueError, "incompatible grid"):
            fit_native(
                data_dir, output, "wrong_grid", 1, 8, 6, 22, "cpu", start_checkpoint=path
            )
        checkpoint["portable_metadata"]["native_sha256"] = "unrelated data"
        foreign = self.root / "foreign.pt"
        torch.save(checkpoint, foreign)
        with self.assertRaisesRegex(ValueError, "not bound to these prepared data"):
            fit_native(
                data_dir, output, "wrong_data", 1, 8, 5, 22, "cpu", start_checkpoint=foreign
            )

    def test_mass_rollout_modes_match_analytic_values_and_gradients(self):
        times = torch.tensor(
            [0.0, 0.25, 0.8, 1.9, 3.0, 4.0, 5.2, 6.0], dtype=torch.float64
        )
        observed_indices = np.arange(len(times)) * 2
        velocity = torch.nn.Parameter(times.new_tensor(0.4))
        growth_offset = torch.nn.Parameter(times.new_tensor(0.2))
        positions = times.new_zeros((2 * len(times) - 1, 2, 1))
        positions[2:8:2, :, 0] = times.new_tensor(
            [[-0.2, 0.3], [0.4, 0.7], [-0.8, 0.1]]
        )
        log_masses = times.new_zeros((len(positions), 2))
        log_masses[2:8:2] = times.new_tensor(
            [[0.3, 0.6], [0.9, 1.2], [0.7, 2.5]]
        ).log()

        def field(positions, log_masses, time, queries):
            return torch.ones_like(queries) * velocity, growth_offset + queries[..., 0]

        model = SimpleNamespace(
            trajectories=torch.nn.Parameter(positions),
            log_masses=torch.nn.Parameter(log_masses),
            observed_times=times,
            count_logmass=times.new_tensor(
                [1.0, 1.5, 3.0, 7.0, 11.0, 9.0, 5.0, 2.0]
            ).log(),
            cfg={"hard_mass": False},
            field=field,
        )
        for mode in ("terminal", "all_endpoints", "reset_endpoints"):
            with self.subTest(mode=mode):
                options = {} if mode == "terminal" else dict(mode=mode)
                with patch(
                    "stitching_reconstruction.native.integrate", wraps=integrate
                ) as integrate_calls:
                    value = mass_rollout_loss(model, observed_indices, 1, 3, 8, **options)
                self.assertEqual(
                    [
                        (float(call.args[3]), float(call.args[4]), call.args[5])
                        for call in integrate_calls.call_args_list
                    ],
                    [(0.25, 0.8, 8), (0.8, 1.9, 8), (1.9, 3.0, 8)],
                )
                endpoints = [4] if mode == "terminal" else [2, 3, 4]
                expected_errors = []
                for endpoint in endpoints:
                    start = endpoint - 1 if mode == "reset_endpoints" else 1
                    grid_index = observed_indices[start]
                    span = times[endpoint] - times[start]
                    expected_end = (
                        log_masses[grid_index]
                        + (growth_offset + positions[grid_index, :, 0]) * span
                        + 0.5 * velocity * span.square()
                    )
                    log_total = torch.logsumexp(expected_end, dim=0)
                    expected_errors.append(
                        (log_total - model.count_logmass[endpoint]).square()
                    )
                expected = expected_errors[0]
                if mode != "terminal":
                    # Window starts at observed index 1, so its endpoints
                    # occur in two, three, and three of the five windows.
                    expected_weights = times.new_tensor([5 / 14, 5 / 21, 5 / 21])
                    expected = (torch.stack(expected_errors) * expected_weights).sum()
                torch.testing.assert_close(value, expected, rtol=1e-12, atol=1e-12)
                field_parameters = (velocity, growth_offset)
                expected_grads = torch.autograd.grad(expected, field_parameters)
                grads = torch.autograd.grad(
                    value,
                    (*field_parameters, model.trajectories, model.log_masses),
                    allow_unused=True,
                )
                for grad, expected_grad in zip(grads[:2], expected_grads):
                    torch.testing.assert_close(grad, expected_grad, rtol=1e-12, atol=1e-12)
                self.assertEqual(grads[2:], (None, None))

    def test_inverse_exposure_gives_all_follow_up_observations_equal_weight(self):
        weights = _inverse_endpoint_exposure(8, 3)
        np.testing.assert_allclose(weights, (5 / 7) / np.array([1, 2, 3, 3, 3, 2, 1]))
        realized = np.zeros(7)
        for start in range(5):
            realized[start : start + 3] += weights[start : start + 3] / 5
        np.testing.assert_allclose(realized, 1 / 7)

    def test_native_training_logs_enabled_mass_rollouts(self):
        self.prepare(dimensions=1, times=(2.0, 2.5, 3.5, 6.0, 9.0))
        settings = self.root / "rollout.json"
        starts = []
        for mode in ("all_endpoints", "reset_endpoints"):
            with self.subTest(mode=mode):
                settings.write_text(
                    json.dumps(
                        dict(
                            rollout_mass_weight_1=0.3,
                            rollout_mass_weight_3=0.2,
                            rollout_mass_steps=2,
                            rollout_mass_every=2,
                            rollout_mass_three_mode=mode,
                            checkpoint_every=3,
                        )
                    )
                )
                with patch(
                    "stitching_reconstruction.native.mass_rollout_loss",
                    wraps=mass_rollout_loss,
                ) as rollouts:
                    fit_native(
                        self.root / "data",
                        self.root / "output",
                        mode,
                        steps=5,
                        particles=8,
                        nodes=7,
                        seed=21,
                        devname="cpu",
                        config_path=settings,
                    )
                starts.append([call.args[2] for call in rollouts.call_args_list])
                self.assertEqual(
                    [call.kwargs["mode"] for call in rollouts.call_args_list],
                    ["terminal", mode, "terminal", mode],
                )
                for call in rollouts.call_args_list:
                    weights = call.kwargs["endpoint_weights"]
                    if call.args[3] == 3:
                        torch.testing.assert_close(
                            weights, torch.tensor([0.5, 0.25, 0.25, 0.5])
                        )
                    else:
                        self.assertIsNone(weights)
                history = self.root / "output/logs" / mode / "training.jsonl"
                records = [json.loads(line) for line in history.read_text().splitlines()]
                self.assertNotIn("rollout_mass_samples", records[1])
                for record in records[2:]:
                    self.assertEqual(record["rollout_mass_samples"], 1)
                    for horizon in (1, 3):
                        self.assertTrue(np.isfinite(record[f"rollout_mass_loss_{horizon}"]))
        self.assertEqual(len(starts), 2)
        self.assertEqual(starts[0], starts[1])


if __name__ == "__main__":
    unittest.main()
