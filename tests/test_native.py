"""Dataset-independent contracts for direct density/count reconstruction."""

import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
for name in ("KEOPS_CACHE_FOLDER", "XDG_CACHE_HOME", "MPLCONFIGDIR"):
    os.environ.setdefault(
        name, str(Path(tempfile.gettempdir()) / "sctrajectory_native_tests" / name)
    )

import numpy as np
import torch
from stitching_reconstruction.io import load_model, read_json
from stitching_reconstruction.native import fit_native, make_model, native_validation
from stitching_reconstruction.native_data import (
    check_native,
    load_native,
    prepare_native,
)
from stitching_reconstruction.native_evaluate import evaluate_native
from stitching_reconstruction.physics.experimental import configuration
from stitching_reconstruction.train import initialize

torch.set_num_threads(2)


class NativeContracts(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def prepare(self, dimensions=3, counts=None):
        generator = np.random.default_rng(18)
        physical_time = np.repeat([2.0, 3.5, 9.0], 16)
        coordinates = generator.normal(size=(len(physical_time), dimensions)).astype(
            np.float32
        )
        coordinates += physical_time[:, None].astype(np.float32) * 0.1
        raw = dict(X=coordinates, time=physical_time)
        if counts is not None:
            raw.update(count_times=np.array([2.0, 3.5, 9.0]), counts=np.asarray(counts))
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


if __name__ == "__main__":
    unittest.main()
