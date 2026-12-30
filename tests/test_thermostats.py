"""
Berendsen and Nose-Hoover thermostats: exact one-step behaviour on free
particles (fast) and NVT runs of a 256-particle LJ liquid (slow).
"""
import functools

import numpy as np
import pytest

from minimd.energy import total_energy
from minimd.forces import lennard_jones_forces
from minimd.initialization import fcc_lattice, maxwell_boltzmann_velocities, temperature
from minimd.integrators import VelocityVerletIntegrator
from minimd.simulation import Simulation
from minimd.system import ParticleSystem
from minimd.thermostats import BerendsenThermostat, NoseHooverIntegrator

DENSITY = 0.8442
CUTOFF = 2.5
DT = 0.005


def zero_forces(positions):
    return np.zeros_like(positions)


def free_gas(t_start, n=100, seed=0):
    masses = np.ones(n)
    rng = np.random.default_rng(seed)
    positions = rng.uniform(0, 5, size=(n, 3))
    return ParticleSystem(positions, maxwell_boltzmann_velocities(masses, t_start, rng=seed), masses)


def test_berendsen_with_tau_equal_dt_sets_target_in_one_step():
    system = free_gas(t_start=2.0)
    thermostat = BerendsenThermostat(VelocityVerletIntegrator(), temperature=0.7, tau=DT)

    thermostat.step(system, zero_forces(system.positions), DT, zero_forces)

    assert np.isclose(temperature(system.velocities, system.masses), 0.7)
    assert np.allclose(system.velocities.sum(axis=0), 0.0, atol=1e-12)


def test_nose_hoover_friction_grows_and_cools_a_hot_gas():
    system = free_gas(t_start=2.0)
    nh = NoseHooverIntegrator(temperature=0.7, tau=0.1)
    ke_start = system.kinetic_energy()

    nh.step(system, zero_forces(system.positions), DT, zero_forces)

    assert nh.xi > 0.0
    assert system.kinetic_energy() < ke_start


def test_nose_hoover_at_target_temperature_with_zero_xi_stays_put():
    """At T = T0 and xi = 0 the thermostat force is zero, so velocities barely change."""
    system = free_gas(t_start=0.7)
    v_start = system.velocities.copy()
    nh = NoseHooverIntegrator(temperature=0.7, tau=0.1)

    nh.step(system, zero_forces(system.positions), DT, zero_forces)

    assert np.allclose(system.velocities, v_start, rtol=1e-6)


def lj_liquid(t_start, seed=42):
    positions, box = fcc_lattice(n_cells=4, density=DENSITY)  # 256 particles
    masses = np.ones(len(positions))
    velocities = maxwell_boltzmann_velocities(masses, t_start, rng=seed)
    lj = dict(box=box, cutoff=CUTOFF)
    return ParticleSystem(positions, velocities, masses), lj, functools.partial(lennard_jones_forces, **lj)


@pytest.mark.slow
def test_berendsen_relaxes_lj_liquid_to_target():
    system, _, force_fn = lj_liquid(t_start=1.5)
    sim = Simulation(system, BerendsenThermostat(VelocityVerletIntegrator(), 0.8, tau=0.1), force_fn)

    temps = []
    for _ in range(20):
        sim.run(25, DT)
        temps.append(temperature(system.velocities, system.masses))

    assert abs(np.mean(temps[10:]) - 0.8) < 0.02
    assert np.allclose(system.velocities.sum(axis=0), 0.0, atol=1e-10)


@pytest.mark.slow
def test_nose_hoover_samples_target_temperature_and_conserves_extended_energy():
    t0 = 0.8
    system, lj, force_fn = lj_liquid(t_start=t0)
    Simulation(system, BerendsenThermostat(VelocityVerletIntegrator(), t0, tau=0.1), force_fn).run(400, DT)

    nh = NoseHooverIntegrator(t0, tau=0.5)
    sim = Simulation(system, nh, force_fn)
    temps, extended = [], []
    for _ in range(80):
        sim.run(20, DT)
        temps.append(temperature(system.velocities, system.masses))
        extended.append((total_energy(system, **lj) + nh.extended_energy_term(system)) / system.num_particles())
    temps, extended = np.array(temps), np.array(extended)

    assert abs(temps.mean() - t0) < 0.03 * t0
    # canonical kinetic-temperature fluctuations: std(T) = T0 sqrt(2/g)
    expected_std = t0 * np.sqrt(2.0 / (3 * system.num_particles() - 3))
    assert 0.6 * expected_std < temps.std() < 1.5 * expected_std

    assert np.max(np.abs(extended - extended[0])) < 2e-3
    assert np.allclose(system.velocities.sum(axis=0), 0.0, atol=1e-10)
