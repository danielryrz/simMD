"""
Initial configurations for bulk simulations: FCC lattice positions and
Maxwell-Boltzmann velocities, in reduced LJ units (k_B = 1).
"""
import numpy as np

FCC_BASIS = np.array([
    [0.0, 0.0, 0.0],
    [0.5, 0.5, 0.0],
    [0.5, 0.0, 0.5],
    [0.0, 0.5, 0.5],
])


def fcc_lattice(n_cells, density):
    """
    Particles on a face-centred cubic lattice filling a cubic periodic box.

    The box holds N = 4 * n_cells**3 particles (e.g. n_cells = 6 gives 864).
    Its side length is chosen so that N / L**3 = density:
        L = (N / density) ** (1/3)

    Returns
    -----------
    :return positions : np.ndarray, shape (N,3), all inside [0, L)
    :return box : float, box side length L
    """
    n_particles = 4 * n_cells**3
    box = (n_particles / density) ** (1.0 / 3.0)
    a = box / n_cells  # lattice constant

    cells = np.array([[i, j, k] for i in range(n_cells) for j in range(n_cells) for k in range(n_cells)], dtype=float)
    # offset by a/4 so no particle sits exactly on the box boundary
    positions = (cells[:, np.newaxis, :] + FCC_BASIS[np.newaxis, :, :]).reshape(-1, 3) * a + a / 4
    return positions, box


def temperature(velocities, masses):
    """
    Instantaneous kinetic temperature T = 2 KE / (3N - 3).
    3 degrees of freedom are removed because total momentum is zero.
    """
    velocities = np.asarray(velocities, dtype=float)
    masses = np.asarray(masses, dtype=float)
    kinetic = 0.5 * np.sum(masses * np.sum(velocities**2, axis=1))
    dof = 3 * velocities.shape[0] - 3
    return 2.0 * kinetic / dof


def maxwell_boltzmann_velocities(masses, temperature_target, rng=None):
    """
    Random velocities from the Maxwell-Boltzmann distribution, with zero total
    momentum and rescaled to exactly `temperature_target`.
    """
    rng = np.random.default_rng(rng)
    masses = np.asarray(masses, dtype=float)

    velocities = rng.normal(size=(masses.shape[0], 3)) * np.sqrt(temperature_target / masses)[:, np.newaxis]

    # remove centre-of-mass drift
    com_velocity = np.sum(masses[:, np.newaxis] * velocities, axis=0) / np.sum(masses)
    velocities -= com_velocity

    velocities *= np.sqrt(temperature_target / temperature(velocities, masses))
    return velocities
