import numpy as np

from minimd.forces import interacting_pairs


def lennard_jones_potential(positions, epsilon=1.0, sigma=1.0, box=None, cutoff=None, shift=True):
    """
    Compute total Lennard-Jones potential energy for a system of particles.

    LJ potential between particles i and j:
        V(r) = 4 * epsilon * [ (sigma / r)**12 - (sigma / r)**6 ]

    With a cutoff, pairs beyond `cutoff` contribute nothing. If `shift` is True
    (the default), the truncated-and-shifted potential V(r) - V(cutoff) is used.
    It is continuous at the cutoff, so the total energy does not jump when a
    pair crosses it and is conserved by a good integrator. The shift is a
    constant per pair, so it does not change the forces.

    Parameters
    -----------
    :param positions: np.ndarray, shape (N,3)
    :param epsilon: float
    :param sigma: float
    :param box: float or None, cubic periodic box side length
    :param cutoff: float or None, interaction cutoff radius (None = all pairs)
    :param shift: bool, shift the potential to zero at the cutoff (only used with a cutoff)

    Returns
    -----------
    :return total_potential : float
    """
    positions = np.asarray(positions, dtype=float)
    _, _, _, r2 = interacting_pairs(positions, box, cutoff)

    inv_r6 = (sigma**2 / r2) ** 3
    pair_energy = 4.0 * epsilon * (inv_r6**2 - inv_r6)

    if cutoff is not None and shift:
        inv_rc6 = (sigma / cutoff) ** 6
        pair_energy -= 4.0 * epsilon * (inv_rc6**2 - inv_rc6)

    return float(np.sum(pair_energy))
