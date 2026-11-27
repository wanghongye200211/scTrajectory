"""Analytic and checkpoint contracts for second-order native Stitching."""

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch
from stitching_reconstruction.io import load_model
from stitching_reconstruction.native import fit_native, mass_rollout_loss
from stitching_reconstruction.native_data import prepare_native
from stitching_reconstruction.physics.experimental import configuration
from stitching_reconstruction.physics.second_order import (
    SecondOrderStitching,
    initial_velocities,
    integrate_phase,
)


class SecondOrderTests(unittest.TestCase):
    def test_ballistic_particles_grow_without_recoil_or_mass_projection(self):
        x = torch.tensor(
            [[[0.0, 1.0], [1.0, 2.0]], [[2.0, 3.0], [3.0, 4.0]]],
            dtype=torch.float64,
        )
        u = x.new_tensor([[[1.0, -0.5], [0.5, 2.0]], [[-2.0, 1.0], [0.0, 0.5]]])
        lm = x.new_tensor([[0.4, 0.6], [1.5, 0.5]]).log()
        growth = x.new_tensor([[0.3, -0.1], [-0.2, 0.6]])
        t0 = x.new_tensor([0.0, 0.75])
        t1 = x.new_tensor([0.5, 2.0])

        def phase_field(positions, velocities, log_masses, time):
            return torch.zeros_like(velocities), growth

        x_end, u_end, lm_end = integrate_phase(
            SimpleNamespace(phase_field=phase_field), x, u, lm, t0, t1, steps=5
        )
        duration = t1 - t0
        torch.testing.assert_close(x_end, x + duration[:, None, None] * u)
        torch.testing.assert_close(u_end, u, rtol=0, atol=0)
        torch.testing.assert_close(lm_end, lm + duration[:, None] * growth)

    def test_damped_motion_converges_under_step_refinement(self):
        x = torch.tensor([[[0.5, 1.0], [-0.5, 2.0]]], dtype=torch.float64)
        u = x.new_tensor([[[1.0, -0.5], [2.0, 1.0]]])
        lm = x.new_tensor([[0.2, 0.8]]).log()
        t0, t1 = x.new_tensor([0.0]), x.new_tensor([1.2])
        damping = 1.3

        def phase_field(positions, velocities, log_masses, time):
            return -damping * velocities, torch.zeros_like(log_masses)

        model = SimpleNamespace(phase_field=phase_field)
        exact_decay = -damping * (t1 - t0)
        exact_u = u * exact_decay.exp()[:, None, None]
        exact_x = x - u * exact_decay.expm1()[:, None, None] / damping
        errors = []
        for steps in (4, 8, 16):
            x_end, u_end, lm_end = integrate_phase(model, x, u, lm, t0, t1, steps)
            torch.testing.assert_close(lm_end, lm, rtol=0, atol=0)
            errors.append(
                ((x_end - exact_x).abs().max(), (u_end - exact_u).abs().max())
            )
        for coarse, medium, fine in zip(*errors):
            self.assertGreater(float(coarse), 3.0 * float(medium))
            self.assertGreater(float(medium), 3.0 * float(fine))
            self.assertLess(float(fine), 0.002)

    def test_initial_velocities_differentiate_quadratic_on_irregular_knots(self):
        grid = torch.tensor([0.0, 0.3, 1.4, 2.0], dtype=torch.float64)
        time = grid[:, None, None]
        linear = grid.new_tensor([[1.0, -2.0], [0.5, 1.5]])
        quadratic = grid.new_tensor([[0.25, 1.0], [-0.8, 2.0]])
        x = 3.0 + time * linear + time.square() * quadratic

        torch.testing.assert_close(
            initial_velocities(x, grid), linear + 2.0 * time * quadratic
        )

    def test_mass_rollout_carries_updated_phase_across_observations(self):
        grid = np.array([0.0, 0.125, 0.25, 0.5, 1.0, 1.5, 2.0])
        observed_indices = np.arange(0, len(grid), 2)
        paths = np.full((len(grid), 2, 1), 5.0)
        paths[0, :, 0] = [0.25, -0.5]
        log_masses = np.zeros((len(grid), 2))
        config = dict(configuration("fixed"), dynamics_order=2, damping=0.0)
        model = SecondOrderStitching(
            paths, log_masses, grid, [1.0], grid[observed_indices], [2, 3, 3, 3], config
        ).double()
        with torch.no_grad():
            model.node_velocities.fill_(3.0)
            model.node_velocities[0, :, 0] = model.grid.new_tensor([0.5, -0.75])
        acceleration = torch.nn.Parameter(model.grid.new_tensor(0.75))
        first_interval = model.observed_times[1]

        def phase_field(positions, velocity, log_mass, time):
            # Accelerate during the first interval. Afterward, growth tracks x.
            first = (time < first_interval)[:, None]
            return (
                torch.ones_like(velocity) * first[:, :, None] * acceleration,
                positions[..., 0] * (~first),
            )

        with patch.object(model, "phase_field", side_effect=phase_field):
            actual = mass_rollout_loss(model, observed_indices, 0, 3, 4)

        x0 = model.trajectories[0, :, 0].detach()
        u0 = model.node_velocities[0, :, 0].detach()
        x1 = x0 + first_interval * u0 + 0.5 * acceleration * first_interval.square()
        u1 = u0 + first_interval * acceleration
        duration = model.observed_times[-1] - first_interval
        final_log_masses = (
            model.log_masses[0].detach() + x1 * duration + 0.5 * u1 * duration.square()
        )
        expected = (final_log_masses.logsumexp(0) - model.count_logmass[-1]).square()
        torch.testing.assert_close(actual, expected)
        expected_gradient = torch.autograd.grad(expected, acceleration)[0]
        actual_gradient, start_velocity_gradient = torch.autograd.grad(
            actual, (acceleration, model.node_velocities), allow_unused=True
        )
        torch.testing.assert_close(actual_gradient, expected_gradient)
        self.assertIsNone(start_velocity_gradient)

    def test_cpu_training_checkpoint_restores_the_fitted_phase(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            times = np.repeat([0.0, 0.5, 2.0], 12)
            coordinates = np.tile(np.linspace(-1.0, 1.0, 12), 3) + 0.2 * times**2
            np.savez(root / "cells.npz", X=coordinates[:, None], time=times)
            prepare_native(root / "cells.npz", root / "data", seed=7)
            config_path = root / "second_order.json"
            config_path.write_text(
                json.dumps(dict(dynamics_order=2, damping=1.0, acceleration_weight=1.0))
            )
            training = fit_native(
                root / "data",
                root / "output",
                "phase",
                steps=2,
                particles=8,
                nodes=5,
                seed=11,
                devname="cpu",
                config_path=config_path,
            )
            model, checkpoint = load_model(training["final_checkpoint"], "cpu")
            with patch(
                "stitching_reconstruction.native.native_validation",
                side_effect=[dict(selection_score=0.0), dict(selection_score=1.0)],
            ):
                branch = fit_native(
                    root / "data",
                    root / "output",
                    "branch",
                    steps=1,
                    particles=8,
                    nodes=5,
                    seed=12,
                    devname="cpu",
                    config_path=config_path,
                    start_checkpoint=training["final_checkpoint"],
                )
            restored, _ = load_model(branch["selected_checkpoint"], "cpu")

        self.assertIsInstance(model, SecondOrderStitching)
        self.assertEqual(checkpoint["config"]["dynamics_order"], 2)
        torch.testing.assert_close(
            model.node_velocities, checkpoint["state_dict"]["node_velocities"]
        )
        initial_x = torch.as_tensor(checkpoint["initial"]["x"], dtype=model.grid.dtype)
        initialized_velocity = initial_velocities(initial_x, model.grid)
        self.assertFalse(torch.allclose(model.node_velocities, initialized_velocity))
        self.assertEqual(branch["selected_step"], 0)
        torch.testing.assert_close(
            restored.node_velocities, model.node_velocities, rtol=0, atol=0
        )
        with torch.no_grad():
            x = model.trajectories[:1]
            lm = model.log_masses[:1]
            velocity = model.node_velocities[:1]
            t0, t1 = model.observed_times[:1], model.observed_times[1:2]
            displacement = (x[:, :, None, :] - x[:, None, :, :]) / model.bandwidth
            log_probabilities = -0.5 * displacement.square().sum(-1) + lm[:, None]
            expected_velocity = log_probabilities.softmax(-1) @ velocity
            torch.testing.assert_close(model.velocity_at(x, 0), expected_velocity)
            force, expected_growth = model.field(x, lm, t0, x)
            acceleration, growth = model.phase_field(x, velocity, lm, t0)
            torch.testing.assert_close(acceleration, force - velocity)
            torch.testing.assert_close(growth, expected_growth)
            end = integrate_phase(model, x, velocity, lm, t0, t1, steps=4)

        for state, initial in zip(end, (x, velocity, lm)):
            self.assertEqual(state.shape, initial.shape)
            self.assertTrue(torch.isfinite(state).all())


if __name__ == "__main__":
    unittest.main()
