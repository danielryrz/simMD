"""
NVE energy conservation for a bulk Lennard-Jones liquid of 864 particles.

State point: reduced density 0.8442 and initial temperature 0.728, which is
the classic LJ liquid near the triple point (Verlet 1967). An FCC lattice
with 6x6x6 unit cells gives 4 * 6**3 = 864 particles in a periodic cube
of side L = (864 / 0.8442)**(1/3) ~ 10.08 sigma.

Interactions use the truncated-and-shifted LJ potential with rc = 2.5 sigma
(the standard choice, and < L/2 as minimum image requires). The shift keeps
the potential continuous at rc, so energy is conserved apart from integration error.
"""
import copy
import functools

import numpy as np
import pytest

from minimd.energy import total_energy
from minimd.forces import lennard_jones_forces
from minimd.initialization import fcc_lattice, maxwell_boltzmann_velocities
from minimd.integrators import EulerIntegrator, VelocityVerletIntegrator
from minimd.simulation import Simulation
from minimd.system import ParticleSystem
from minimd.thermostats import BerendsenThermostat

DENSITY = 0.8442
TEMPERATURE = 0.728
CUTOFF = 2.5
DT = 0.005
STEPS = 300
SAMPLE_EVERY = 10


def run_nve(integrator):
    positions, box = fcc_lattice(n_cells=6, density=DENSITY)
    masses = np.ones(len(positions))
    velocities = maxwell_boltzmann_velocities(masses, TEMPERATURE, rng=42)
    system = ParticleSystem(positions, velocities, masses)

    lj = dict(box=box, cutoff=CUTOFF)
    sim = Simulation(system, integrator, functools.partial(lennard_jones_forces, **lj))

    energies = [total_energy(system, **lj)]
    for _ in range(STEPS // SAMPLE_EVERY):
        sim.run(SAMPLE_EVERY, DT)
        energies.append(total_energy(system, **lj))

    return system, np.array(energies) / system.num_particles()


@pytest.fixture(scope="module")
def verlet_run():
    return run_nve(VelocityVerletIntegrator())


@pytest.mark.slow
def test_system_has_864_particles(verlet_run):
    system, _ = verlet_run
    assert system.num_particles() == 864


@pytest.mark.slow
def test_velocity_verlet_conserves_energy_864_particles(verlet_run):
    """Total energy per particle stays within 5e-4 epsilon of its start value, and has no systematic drift."""
    system, e = verlet_run

    assert np.max(np.abs(e - e[0])) < 5e-4

    # drift: slope of a linear fit, in energy per particle per unit reduced time
    t = np.arange(len(e)) * SAMPLE_EVERY * DT
    slope = np.polyfit(t, e, 1)[0]
    assert abs(slope) < 1e-4

    # total momentum stays zero (PBC + pairwise forces)
    assert np.allclose((system.masses[:, None] * system.velocities).sum(axis=0), 0.0, atol=1e-10)


@pytest.mark.slow
def test_velocity_verlet_energy_fluctuation_scales_as_dt_squared():
    """
    Velocity Verlet is second order, so the RMS fluctuation of the total energy
    should drop by ~4 when dt is halved. A 256-particle liquid is equilibrated
    once at T = 0.8, then run for the same NVE time with dt and dt/2 from the same state.
    """
    positions, box = fcc_lattice(n_cells=4, density=DENSITY)
    masses = np.ones(len(positions))
    system = ParticleSystem(positions, maxwell_boltzmann_velocities(masses, 0.8, rng=42), masses)
    lj = dict(box=box, cutoff=CUTOFF)
    force_fn = functools.partial(lennard_jones_forces, **lj)
    Simulation(system, BerendsenThermostat(VelocityVerletIntegrator(), 0.8, tau=0.1), force_fn).run(600, DT)

    def rms_energy_fluctuation(dt, total_time=1.6, sample_time=0.04):
        run = copy.deepcopy(system)
        sim = Simulation(run, VelocityVerletIntegrator(), force_fn)
        every = round(sample_time / dt)
        energies = [total_energy(run, **lj)]
        for _ in range(round(total_time / sample_time)):
            sim.run(every, dt)
            energies.append(total_energy(run, **lj))
        return np.std(energies)

    ratio = rms_energy_fluctuation(0.008) / rms_energy_fluctuation(0.004)
    assert 3.0 < ratio < 5.0


@pytest.mark.slow
def test_velocity_verlet_conserves_energy_better_than_euler(verlet_run):
    _, e_verlet = verlet_run
    _, e_euler = run_nve(EulerIntegrator())

    # Euler is symplectic so it stays bounded (no blow-up), but its fluctuations are much larger
    # (first order); they peak at ~0.02 per particle while the initial lattice melts.
    assert np.max(np.abs(e_euler - e_euler[0])) < 5e-2
    assert np.max(np.abs(e_verlet - e_verlet[0])) < 0.2 * np.max(np.abs(e_euler - e_euler[0]))
