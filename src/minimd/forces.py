from functools import lru_cache

import numpy as np


@lru_cache(maxsize=8)
def _pair_indices(n):
    """Indices (i, j) of all unique pairs i < j, cached per particle count."""
    return np.triu_indices(n, k=1)


def interacting_pairs(positions, box=None, cutoff=None):
    """
    Unique particle pairs (i < j) that interact, with their displacement vectors.

    With a periodic cubic box of side length `box`, the minimum image
    convention is applied: each displacement is wrapped to the nearest
    periodic image, so positions do not need to be wrapped back into the box.
    Coincident particles (r == 0) are skipped to avoid division by zero, and
    pairs with r >= cutoff are dropped.

    Parameters
    -----------
    :param positions: np.ndarray, shape (N,3)
    :param box: float or None, cubic box side length (None = no periodic boundaries)
    :param cutoff: float or None, interaction cutoff radius (None = all pairs)

    Returns
    -----------
    :return i, j : np.ndarray, shape (P,), particle indices of each pair
    :return r_ij : np.ndarray, shape (P,3), r_ij = r_j - r_i
    :return r2 : np.ndarray, shape (P,), squared distances
    """
    if cutoff is not None and box is not None and cutoff > box / 2:
        raise ValueError("cutoff must be <= box / 2 for the minimum image convention")

    i, j = _pair_indices(positions.shape[0])
    r_ij = positions[j] - positions[i]
    if box is not None:
        r_ij -= box * np.round(r_ij / box)
    r2 = np.einsum("pk,pk->p", r_ij, r_ij)

    keep = r2 > 0.0
    if cutoff is not None:
        keep &= r2 < cutoff**2
    return i[keep], j[keep], r_ij[keep], r2[keep]


def _lj_force_over_r(r2, epsilon, sigma):
    """|F(r)| / r for LJ pairs with squared distance r2, so the force on j is coef * r_ij."""
    inv_r6 = (sigma**2 / r2) ** 3
    return 24.0 * epsilon * (2.0 * inv_r6**2 - inv_r6) / r2


def lennard_jones_virial(positions, epsilon=1.0, sigma=1.0, box=None, cutoff=None):
    """
    Pair virial W = sum over pairs i<j of r_ij . F_ij, where F_ij is the force
    on j from i. For LJ this is sum of r * F(r) = sum of 24 eps [2 (s/r)^12 - (s/r)^6].

    Used for the pressure: P = rho * T + W / (3 V). It needs the same `box` and
    `cutoff` as the forces. The energy shift at the cutoff does not change it.
    The impulsive contribution of the force jump at rc is not included.

    :return W : float
    """
    positions = np.asarray(positions, dtype=float)
    _, _, _, r2 = interacting_pairs(positions, box, cutoff)
    return float(np.sum(_lj_force_over_r(r2, epsilon, sigma) * r2))


def lennard_jones_forces(positions, epsilon=1.0, sigma=1.0, box=None, cutoff=None):
    """
    Compute Lennard-Jones forces for all particle pairs.

    LJ potential between particles i and j:
        V(r) = 4 * epsilon * [ (sigma / r)**12 - (sigma / r)**6 ]

    The force is the negative gradient of the potential:
        F(r) = -dV/dr
    which at sigma = 1 gives:
        F(r) = 24 * epsilon * [ 2*(r**-13) - (r**-7) ] * r_ij / r

    Pairs beyond `cutoff` contribute no force. The force is the same for the
    plain truncated potential and the truncated-and-shifted potential, because
    the energy shift is a constant.

    Parameters
    -----------
    :param positions: np.ndarray, shape (N,3)
    :param epsilon: float
    :param sigma: float
    :param box: float or None, cubic periodic box side length
    :param cutoff: float or None, interaction cutoff radius (None = all pairs)

    Returns
    -----------
    :return forces : np.ndarray, shape (N,3)
    """
    positions = np.asarray(positions, dtype=float)
    n = positions.shape[0]
    i, j, r_ij, r2 = interacting_pairs(positions, box, cutoff)

    force_vec = _lj_force_over_r(r2, epsilon, sigma)[:, np.newaxis] * r_ij

    forces = np.zeros_like(positions)
    for k in range(3):
        forces[:, k] = np.bincount(j, weights=force_vec[:, k], minlength=n) \
                     - np.bincount(i, weights=force_vec[:, k], minlength=n)  # Newton's 3rd law
    return forces
