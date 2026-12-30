"""
Structural and thermodynamic observables: radial distribution function g(r),
pressure from the virial, and Lennard-Jones long-range (tail) corrections.

Everything is in reduced LJ units (k_B = 1) and assumes a cubic periodic box.
"""
import numpy as np

from minimd.forces import interacting_pairs, lennard_jones_virial
from minimd.initialization import temperature


def radial_distribution(positions, box, r_max=None, n_bins=200):
    """
    Radial distribution function g(r) of one frame, or the average over frames.

    The pair-distance histogram is divided by the count expected for an ideal
    gas at the same density in each spherical shell:
        N/2 * rho * 4/3 pi (r_hi^3 - r_lo^3)
    so g(r) -> 1 for an uncorrelated fluid.

    Parameters
    -----------
    :param positions: np.ndarray, shape (N,3) for one frame or (F,N,3) for F frames
    :param box: float, cubic box side length
    :param r_max: float, largest distance (default and maximum: box / 2)
    :param n_bins: int, number of histogram bins

    Returns
    -----------
    :return r : np.ndarray, shape (n_bins,), bin centres
    :return g : np.ndarray, shape (n_bins,)
    """
    frames = np.asarray(positions, dtype=float)
    if frames.ndim == 2:
        frames = frames[np.newaxis]
    if r_max is None:
        r_max = box / 2
    n_frames, n = frames.shape[:2]

    edges = np.linspace(0.0, r_max, n_bins + 1)
    counts = np.zeros(n_bins)
    for frame in frames:
        _, _, _, r2 = interacting_pairs(frame, box=box, cutoff=r_max)
        counts += np.histogram(np.sqrt(r2), bins=edges)[0]

    density = n / box**3
    shell_volumes = 4.0 / 3.0 * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    ideal = n_frames * 0.5 * n * density * shell_volumes
    r = 0.5 * (edges[1:] + edges[:-1])
    return r, counts / ideal


def pressure(system, box, epsilon=1.0, sigma=1.0, cutoff=None):
    """
    Instantaneous pressure from the virial theorem:
        P = rho * T + W / (3 V)
    with the kinetic temperature T (3N - 3 degrees of freedom) and the LJ pair
    virial W. No tail correction is added; see `lj_tail_corrections`.
    """
    volume = box**3
    density = system.num_particles() / volume
    kinetic_t = temperature(system.velocities, system.masses)
    w = lennard_jones_virial(system.positions, epsilon, sigma, box=box, cutoff=cutoff)
    return density * kinetic_t + w / (3.0 * volume)


def lj_tail_corrections(density, cutoff, epsilon=1.0, sigma=1.0):
    """
    Standard long-range corrections for the LJ potential truncated at rc,
    assuming g(r) = 1 beyond rc (Allen & Tildesley, eqs. 2.143-2.144):
        U_tail / N = 8/3 pi rho eps s^3 [ 1/3 (s/rc)^9 - (s/rc)^3 ]
        P_tail     = 16/3 pi rho^2 eps s^3 [ 2/3 (s/rc)^9 - (s/rc)^3 ]

    They apply to the plain truncated potential, not the shifted one; use
    `truncation_shift_energy` to convert a shifted energy first.

    :return energy_per_particle, pressure : floats
    """
    sr3 = (sigma / cutoff) ** 3
    sr9 = sr3**3
    u = 8.0 / 3.0 * np.pi * density * epsilon * sigma**3 * (sr9 / 3.0 - sr3)
    p = 16.0 / 3.0 * np.pi * density**2 * epsilon * sigma**3 * (2.0 * sr9 / 3.0 - sr3)
    return u, p


def truncation_shift_energy(positions, box, cutoff, epsilon=1.0, sigma=1.0):
    """
    Energy to add to the truncated-and-shifted LJ potential to get the plain
    truncated one: n_pairs(r < rc) * V(rc), because each pair inside rc was
    shifted by -V(rc).
    """
    i, _, _, _ = interacting_pairs(np.asarray(positions, dtype=float), box=box, cutoff=cutoff)
    sr6 = (sigma / cutoff) ** 6
    v_rc = 4.0 * epsilon * (sr6**2 - sr6)
    return len(i) * v_rc
