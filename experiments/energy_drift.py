"""
Energy drift of semi-implicit Euler vs. Velocity Verlet for a bulk LJ liquid:
864 particles (6x6x6 FCC cells) in a periodic box at reduced density 0.8442,
initial temperature 0.728, truncated-and-shifted LJ with rc = 2.5 sigma.
"""
import functools

import numpy as np
import matplotlib.pyplot as plt

from minimd.system import ParticleSystem
from minimd.forces import lennard_jones_forces
from minimd.integrators import EulerIntegrator, VelocityVerletIntegrator
from minimd.initialization import fcc_lattice, maxwell_boltzmann_velocities
from minimd.simulation import Simulation
from minimd.energy import total_energy

print("Running energy drift experiment...")


# Standard benchmark parameters for a bulk LJ liquid, from Allen & Tildesley (Computer Simulation of Liquids, 2nd edition, 2017):
# Representing the triple point of liquid argon, which is at reduced density 0.8442 and reduced temperature 0.722 (in LJ units).
density = 0.8442
temperature = 0.722

# cutoff distance [sigma units]: 
# 1. computing pair interactions for every particle scales poorly with N, and with r**-6 and r**-12 potentials, the forces are dominated by the nearest neighbors, so we can ignore far away particles.
# 2. the minimum image convention requires that the cutoff be less than half the box length, which is 6**(1/3) / density**(1/3) / 2 = 2.5 sigma for this system. 
# 3. cutoff = 2.5 sigma is the standard LJ cutoff in the literature (Allen & Tildesley, Frenkel & Smit)
cutoff = 2.5 # [sigma units]

if cutoff > 6**(1/3) / density**(1/3) / 2:
    raise ValueError("cutoff must be <= box / 2 for the minimum image convention")


positions, box = fcc_lattice(n_cells=6, density=density)
masses = np.ones(len(positions))
velocities = maxwell_boltzmann_velocities(masses, temperature, rng=42)
lj = dict(box=box, cutoff=cutoff)
force_fn = functools.partial(lennard_jones_forces, **lj)

print(f"N = {len(positions)} particles, box L = {box:.4f} sigma")

dt = 0.005
steps = 1000
sample_every = 10


def run(integrator):
    system = ParticleSystem(positions, velocities, masses)
    sim = Simulation(system, integrator, force_fn)
    energies = [total_energy(system, **lj)]

    for _ in range(steps // sample_every):
        sim.run(sample_every, dt)
        energies.append(total_energy(system, **lj))

    return np.array(energies) / system.num_particles()


euler_E = run(EulerIntegrator())
verlet_E = run(VelocityVerletIntegrator())

print("Euler energy drift per particle:", euler_E[-1] - euler_E[0])
print("Verlet energy drift per particle:", verlet_E[-1] - verlet_E[0])

# plotting
t = np.arange(len(euler_E)) * sample_every * dt

plt.figure(figsize=(8, 5))

plt.plot(t, euler_E, label="Semi-implicit Euler")
plt.plot(t, verlet_E, label="Velocity Verlet")

plt.xlabel("Time (reduced units)")
plt.ylabel("Total energy per particle (epsilon)")
plt.title("Energy Drift Comparison, N = 864 LJ liquid")

plt.legend()
plt.tight_layout()
plt.show()
