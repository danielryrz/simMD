"""
Thermostats for constant-temperature (NVT) runs.

Both follow the integrator protocol `step(system, forces, dt, force_fn) -> forces`,
so they plug straight into `Simulation`. Temperatures use 3N - 3 degrees of
freedom, the same as `initialization.temperature`, because total momentum is zero.
"""
import numpy as np

from minimd.initialization import temperature
from minimd.integrators import VelocityVerletIntegrator


def _degrees_of_freedom(system):
    return 3 * system.num_particles() - 3


class BerendsenThermostat:
    """
    Berendsen weak-coupling thermostat wrapped around any integrator.

    After each integrator step the velocities are scaled by
        lambda = sqrt(1 + dt/tau * (T0/T - 1))
    so T relaxes exponentially to T0 with time constant tau. Uniform scaling
    keeps the total momentum at zero.

    Use it for equilibration only: it suppresses kinetic-energy fluctuations,
    so it does not sample the canonical ensemble. Use `NoseHooverIntegrator`
    for production runs.
    """

    def __init__(self, integrator, temperature, tau):
        self.integrator = integrator
        self.temperature = temperature
        self.tau = tau

    def step(self, system, forces, dt, force_fn):
        new_forces = self.integrator.step(system, forces, dt, force_fn)
        current = temperature(system.velocities, system.masses)
        scale = np.sqrt(max(0.0, 1.0 + dt / self.tau * (self.temperature / current - 1.0)))
        system.velocities *= scale
        return new_forces


class NoseHooverIntegrator:
    """
    Velocity Verlet with a single Nose-Hoover thermostat (no chain).

    The thermostat variable xi is a friction coefficient with "mass"
    Q = g * T0 * tau**2 (g = 3N - 3 degrees of freedom, tau = thermostat period):
        dv/dt   = F/m - xi * v
        dxi/dt  = (2 KE - g T0) / Q
        deta/dt = xi
    One step is a symmetric (Trotter) splitting:
        half thermostat update (dt/2) -> Velocity Verlet step (dt) -> half thermostat update (dt/2)
    which is time-reversible and conserves the extended energy
        H = KE + PE + Q xi**2 / 2 + g T0 eta
    (`total_energy(system) + extended_energy_term(system)`), a good check on dt.

    The integrator stores xi and eta, so use one instance per trajectory.
    """

    def __init__(self, temperature, tau, xi=0.0):
        self.temperature = temperature
        self.tau = tau
        self.xi = xi
        self.eta = 0.0
        self._verlet = VelocityVerletIntegrator()

    def mass(self, system):
        return _degrees_of_freedom(system) * self.temperature * self.tau**2

    def extended_energy_term(self, system):
        """Q xi^2 / 2 + g T0 eta: add to the total energy to get the conserved quantity."""
        g = _degrees_of_freedom(system)
        return 0.5 * self.mass(system) * self.xi**2 + g * self.temperature * self.eta

    def _half_thermostat(self, system, dt):
        g = _degrees_of_freedom(system)
        q = self.mass(system)
        target = g * self.temperature

        self.xi += 0.25 * dt * (2.0 * system.kinetic_energy() - target) / q
        system.velocities *= np.exp(-0.5 * dt * self.xi)
        self.eta += 0.5 * dt * self.xi
        self.xi += 0.25 * dt * (2.0 * system.kinetic_energy() - target) / q

    def step(self, system, forces, dt, force_fn):
        self._half_thermostat(system, dt)
        new_forces = self._verlet.step(system, forces, dt, force_fn)
        self._half_thermostat(system, dt)
        return new_forces
