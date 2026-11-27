"""Damped particle acceleration with co-moving mass sources."""

import torch
from torch import nn

from .experimental import FlexibleStitching


def initial_velocities(positions, grid):
    """Differentiate local quadratic interpolants on a nonuniform time grid."""
    widths = grid.diff()[:, None, None]
    secants = positions.diff(dim=0) / widths
    if len(secants) == 1:
        return torch.cat((secants, secants))
    curvature = (secants[1:] - secants[:-1]) / (widths[1:] + widths[:-1])
    return torch.cat(
        (
            secants[:1] - widths[:1] * curvature[:1],
            secants[:-1] + widths[:-1] * curvature,
            secants[-1:] + widths[-1:] * curvature[-1:],
        )
    )


class SecondOrderStitching(FlexibleStitching):
    """Fit particle positions, velocities, and log masses at time knots.

    The inherited field supplies force per unit mass and the growth rate.
    Added and removed mass carries its particle's velocity, so acceleration
    consists of that force and damping alone.
    """

    def __init__(self, x, lm, grid, bw, obs, targets, cfg):
        super().__init__(x, lm, grid, bw, obs, targets, cfg)
        self.node_velocities = nn.Parameter(
            initial_velocities(self.trajectories.detach(), self.grid)
        )

    def phase_field(self, x, u, lm, t):
        force, growth = self.field(x, lm, t, x)
        return force - self.cfg["damping"] * u, growth

    def velocity_at(self, queries, grid_index):
        """Interpolate velocity at queries using only the specified fitted knot."""
        x = self.trajectories[grid_index : grid_index + 1].expand(
            queries.shape[0], -1, -1
        )
        lm = self.log_masses[grid_index : grid_index + 1].expand(queries.shape[0], -1)
        weights = (self.log_components(x, queries) + lm[:, None, :]).softmax(dim=-1)
        return weights @ self.node_velocities[grid_index]

    def transport_residuals(self, ids, dt, position_rate, force0, force1, weights):
        """Trapezoidal defects for position and velocity over sampled intervals."""
        u0, u1 = self.node_velocities[ids], self.node_velocities[ids + 1]
        mean_velocity = 0.5 * (u0 + u1)
        acceleration = (u1 - u0) / dt[:, None, None]
        force = 0.5 * (force0 + force1)
        kinematic = position_rate - mean_velocity
        dynamic = acceleration + self.cfg["damping"] * mean_velocity - force
        return (
            (weights * kinematic.square().sum(-1)).sum(-1),
            (weights * dynamic.square().sum(-1)).sum(-1),
        )


def integrate_phase(model, x, u, lm, t0, t1, steps):
    """Differentiable Heun steps on (position, velocity, log mass)."""
    if steps < 1:
        raise ValueError("Phase integration requires at least one step.")
    dt = (t1 - t0) / steps
    motion_step = dt[:, None, None]
    mass_step = dt[:, None]
    for k in range(steps):
        t = t0 + k * dt
        acceleration, growth = model.phase_field(x, u, lm, t + 1e-6 * dt)
        xp = x + motion_step * u
        up = u + motion_step * acceleration
        lp = lm + mass_step * growth
        next_acceleration, next_growth = model.phase_field(
            xp, up, lp, t + (1 - 1e-6) * dt
        )
        x = x + 0.5 * motion_step * (u + up)
        u = u + 0.5 * motion_step * (acceleration + next_acceleration)
        lm = lm + 0.5 * mass_step * (growth + next_growth)
    return x, u, lm
