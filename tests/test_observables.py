"""
Observables: g(r), the LJ virial and pressure, and tail corrections.
"""
import numpy as np

from minimd.forces import lennard_jones_virial
from minimd.initialization import fcc_lattice
from minimd.observables import (
    lj_tail_corrections,
    pressure,
    radial_distribution,
    truncation_shift_energy,
)
from minimd.potential_energy import lennard_jones_potential
from minimd.system import ParticleSystem


def perturbed_fcc(n_cells=3, density=0.8, noise=0.05, seed=0):
    positions, box = fcc_lattice(n_cells, density)
    rng = np.random.default_rng(seed)
    return positions + rng.normal(scale=noise, size=positions.shape), box


def test_g_of_r_of_uniform_random_points_is_one():
    rng = np.random.default_rng(3)
    box = 10.0
    frames = rng.uniform(0, box, size=(10, 500, 3))

    r, g = radial_distribution(frames, box, n_bins=50)

    mid = (r > 1.0) & (r < 4.5)
    assert abs(g[mid].mean() - 1.0) < 0.02
    assert np.all(np.abs(g[mid] - 1.0) < 0.2)


def test_g_of_r_of_fcc_lattice_peaks_at_nearest_neighbour_distance():
    positions, box = fcc_lattice(n_cells=3, density=1.0)
    nearest = (box / 3) / np.sqrt(2)

    r, g = radial_distribution(positions, box, n_bins=200)

    assert np.all(g[r < nearest - 0.05] == 0.0)
    assert abs(r[np.argmax(g)] - nearest) < box / 2 / 200


def test_virial_matches_double_loop_reference():
    positions, box = perturbed_fcc()
    cutoff = 2.0

    w_ref = 0.0
    for i in range(len(positions)):
        for j in range(i + 1, len(positions)):
            d = positions[j] - positions[i]
            d -= box * np.round(d / box)
            r = np.linalg.norm(d)
            if r < cutoff:
                w_ref += 24 * (2 * r**-12 - r**-6)

    assert np.isclose(lennard_jones_virial(positions, box=box, cutoff=cutoff), w_ref)


def test_virial_equals_volume_derivative_of_potential():
    """W = -3V dU/dV: scale positions and box by lambda, then W = -dU/dlambda at lambda = 1."""
    positions, box = perturbed_fcc()
    cutoff, delta = 2.0, 1e-5

    def u(scale):
        return lennard_jones_potential(positions * scale, box=box * scale, cutoff=cutoff)

    dudl = (u(1 + delta) - u(1 - delta)) / (2 * delta)
    assert np.isclose(lennard_jones_virial(positions, box=box, cutoff=cutoff), -dudl, rtol=1e-6)


def test_pressure_of_ideal_gas_is_rho_t():
    """Particles further apart than the cutoff feel no force, so P = rho T exactly."""
    box = 20.0
    positions = np.array([[x, y, z] for x in (2, 8, 14) for y in (2, 8, 14) for z in (2, 8, 14)], dtype=float)
    velocities = np.random.default_rng(0).normal(size=positions.shape)
    velocities -= velocities.mean(axis=0)
    system = ParticleSystem(positions, velocities, np.ones(len(positions)))

    t = 2 * system.kinetic_energy() / (3 * len(positions) - 3)
    assert np.isclose(pressure(system, box, cutoff=2.5), len(positions) / box**3 * t)


def test_tail_corrections_match_numerical_integrals():
    """
    With g(r) = 1 beyond rc:
        U_tail/N = 2 pi rho  int_rc^inf r^2 V(r) dr
        P_tail   = -2/3 pi rho^2 int_rc^inf r^3 V'(r) dr
    """
    rho, rc = 0.8442, 2.5
    r = np.linspace(rc, 200.0, 2_000_001)
    v = 4 * (r**-12 - r**-6)
    dv = 4 * (-12 * r**-13 + 6 * r**-7)

    def integrate(y):  # trapezoid rule (np.trapezoid needs numpy >= 2)
        return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(r)))

    u, p = lj_tail_corrections(rho, rc)

    assert np.isclose(u, 2 * np.pi * rho * integrate(r**2 * v), rtol=1e-4)
    assert np.isclose(p, -2 / 3 * np.pi * rho**2 * integrate(r**3 * dv), rtol=1e-4)


def test_truncation_shift_energy_recovers_unshifted_potential():
    positions, box = perturbed_fcc()
    cutoff = 2.0
    shifted = lennard_jones_potential(positions, box=box, cutoff=cutoff)
    unshifted = lennard_jones_potential(positions, box=box, cutoff=cutoff, shift=False)

    assert np.isclose(shifted + truncation_shift_energy(positions, box, cutoff), unshifted)
