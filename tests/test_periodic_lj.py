"""
Fast unit tests for the bulk-simulation physics: periodic boundaries,
minimum image convention, truncated-and-shifted LJ, and initialization.
"""
import numpy as np
import pytest

from minimd.forces import lennard_jones_forces
from minimd.initialization import fcc_lattice, maxwell_boltzmann_velocities, temperature
from minimd.integrators import EulerIntegrator
from minimd.potential_energy import lennard_jones_potential
from minimd.system import ParticleSystem


def reference_lj(positions, epsilon=1.0, sigma=1.0):
    """Straightforward O(N^2) double loop, used to check the vectorized code."""
    n = len(positions)
    forces = np.zeros_like(positions)
    energy = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            r_ij = positions[j] - positions[i]
            r = np.linalg.norm(r_ij)
            sr6 = (sigma / r) ** 6
            energy += 4 * epsilon * (sr6**2 - sr6)
            f = 24 * epsilon / r * (2 * sr6**2 - sr6) * r_ij / r
            forces[i] -= f
            forces[j] += f
    return forces, energy


def test_vectorized_lj_matches_reference_loop():
    rng = np.random.default_rng(1)
    positions = rng.uniform(0, 4, size=(20, 3))

    ref_forces, ref_energy = reference_lj(positions, epsilon=1.3, sigma=0.9)

    assert np.allclose(lennard_jones_forces(positions, epsilon=1.3, sigma=0.9), ref_forces)
    assert np.isclose(lennard_jones_potential(positions, epsilon=1.3, sigma=0.9), ref_energy)


def test_minimum_image_across_boundary():
    """Two particles near opposite faces are 1.0 apart through the boundary, not 9.0."""
    box = 10.0
    periodic = np.array([[0.5, 0.0, 0.0], [9.5, 0.0, 0.0]])
    direct = np.array([[0.5, 0.0, 0.0], [-0.5, 0.0, 0.0]])

    assert np.allclose(lennard_jones_forces(periodic, box=box), lennard_jones_forces(direct))
    assert np.isclose(lennard_jones_potential(periodic, box=box), lennard_jones_potential(direct))


def test_cutoff_removes_distant_pairs_and_shift_makes_energy_zero_at_cutoff():
    cutoff = 2.5
    beyond = np.array([[0.0, 0.0, 0.0], [2.6, 0.0, 0.0]])
    assert np.allclose(lennard_jones_forces(beyond, cutoff=cutoff), 0.0)
    assert lennard_jones_potential(beyond, cutoff=cutoff) == 0.0

    just_inside = np.array([[0.0, 0.0, 0.0], [cutoff - 1e-9, 0.0, 0.0]])
    assert abs(lennard_jones_potential(just_inside, cutoff=cutoff)) < 1e-9  # shifted: continuous at rc
    assert lennard_jones_potential(just_inside, cutoff=cutoff, shift=False) < -0.016  # unshifted V(2.5)


def test_cutoff_larger_than_half_box_is_rejected():
    with pytest.raises(ValueError):
        lennard_jones_forces(np.zeros((2, 3)) + [[0, 0, 0], [1, 0, 0]], box=4.0, cutoff=2.5)


def test_periodic_forces_are_negative_gradient_of_potential():
    """F = -dV/dx checked by central finite differences, with PBC and cutoff."""
    positions, box = fcc_lattice(n_cells=2, density=0.8442)  # 32 particles, L ~ 3.36
    rng = np.random.default_rng(2)
    positions = positions + rng.normal(scale=0.05, size=positions.shape)
    lj = dict(box=box, cutoff=box / 2)

    forces = lennard_jones_forces(positions, **lj)

    h = 1e-6
    for particle, axis in [(0, 0), (5, 1), (17, 2), (31, 0)]:
        plus, minus = positions.copy(), positions.copy()
        plus[particle, axis] += h
        minus[particle, axis] -= h
        numerical = -(lennard_jones_potential(plus, **lj) - lennard_jones_potential(minus, **lj)) / (2 * h)
        assert np.isclose(forces[particle, axis], numerical, rtol=1e-5, atol=1e-6)

    # Newton's 3rd law: no net force on the system
    assert np.allclose(forces.sum(axis=0), 0.0, atol=1e-10)


def test_fcc_lattice_864_particles():
    density = 0.8442
    positions, box = fcc_lattice(n_cells=6, density=density)

    assert positions.shape == (864, 3)
    assert np.isclose(864 / box**3, density)
    assert np.all((positions >= 0) & (positions < box))

    # nearest neighbour distance in FCC is a / sqrt(2), with a = L / 6
    nearest = (box / 6) / np.sqrt(2)
    d = positions[1:] - positions[0]
    d -= box * np.round(d / box)
    assert np.isclose(np.min(np.linalg.norm(d, axis=1)), nearest)


def test_maxwell_boltzmann_velocities_zero_momentum_and_target_temperature():
    masses = np.ones(864)
    v = maxwell_boltzmann_velocities(masses, 0.728, rng=0)

    assert np.allclose((masses[:, None] * v).sum(axis=0), 0.0)
    assert np.isclose(temperature(v, masses), 0.728)


def test_euler_returns_forces_at_new_positions():
    """With force_fn, Euler must return forces for the updated positions so Simulation can reuse them."""
    system = ParticleSystem([[0, 0, 0], [1.0, 0, 0]], [[0, 0, 0], [0, 0, 0]], [1.0, 1.0])
    forces = lennard_jones_forces(system.positions)

    returned = EulerIntegrator().step(system, forces, 0.01, lennard_jones_forces)

    assert np.allclose(returned, lennard_jones_forces(system.positions))
    assert not np.allclose(returned, forces)
