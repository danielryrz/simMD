"""
Integrator implementation for minimd. 
"""
import numpy as np


class EulerIntegrator:
    """
    Semi-implicit (symplectic) Euler time integration - used as a starting integrator for simplicity and testing.
    It differs from explicit Euler, which would update positions with the *current* velocities.
    Advantages: simple to implement, computationally inexpensive, symplectic, so energy
    oscillates around a bounded value instead of growing without limit as with explicit Euler.
    It is symplectic, i.e. it preserves the phase-space geometry of Hamiltonian systems.
    Disadvantages: first order accurate, so energy fluctuations are larger than with Velocity Verlet
    for the same dt, and it is not time-reversible.
    How it works:
    1) based on acting Force, finds current accelerations
    2) updates next step velocities using current accelerations.
    3) updates next step positions using next step velocities (this is what makes it semi-implicit).
    """

    def step(self, system, forces, dt, force_fn=None):
        """
        Advance the system by one time step using Euler integration 

        Parameters:
            system (ParticleSystem): system to update
            forces (np.ndarray): shape (N,3)
            dt (float): time step 
            force_fn (callable, optional): recomputes forces at the new positions.
                If given, the returned forces belong to the updated positions, which
                is what Simulation needs to pass them into the next step. If omitted,
                the input forces are returned unchanged (single-step use only).
        """

        accelerations = forces / system.masses[:, np.newaxis]

        system.velocities += accelerations * dt
        system.positions += system.velocities * dt

        if force_fn is None:
            return forces
        return force_fn(system.positions)


class VelocityVerletIntegrator:
    """
    Velocity Verlet time integration - commonly used in MD simulations. 
    Advantages: good energy conservation, time-reversible, symplectic (preserves phase space volume),
    it is second order accurate, so energy fluctuations are smaller than with Euler for the same dt.
    Disadvantages: it doesn't handle velocity dependent forces (e.g. friction) well.
    Overall balances efficiency with energy conservation well for MD.
    How it works (kick-drift-kick form, algebraically identical to the
    position/velocity form x += v*dt + a*dt²/2, v += (a + a_new)*dt/2):
    1) half kick: v += a * dt/2, using the current forces.
    2) drift: x += v * dt, using the half-step velocities.
    3) computes new forces at the updated positions.
    4) half kick: v += a_new * dt/2, using the new forces.
    """

    def step(self, system, forces, dt, force_fn):
        """
        Advance the system by one time step using Velocity Verlet integration

        Parameters:
        -----------
        system : ParticleSystem, system to update
        forces : np.ndarray, shape (N,3)
            Forces acting on particles at current time step
        dt : float, time step
        force_fn : callable 
            Function to recompute forces from given positions
        """
        half_dt_inv_m = 0.5 * dt / system.masses[:, None]

        # 1) Half kick with the current forces
        system.velocities += forces * half_dt_inv_m

        # 2) Drift with the half-step velocities
        system.positions += system.velocities * dt

        # 3) Forces at the new positions
        new_forces = force_fn(system.positions)

        # 4) Half kick with the new forces
        system.velocities += new_forces * half_dt_inv_m

        return new_forces