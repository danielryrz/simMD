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

    inv_r6 = (sigma**2 / r2) ** 3
    inv_r12 = inv_r6**2

    # |F| / r, so that the force on j is coef * r_ij
    coef = 24.0 * epsilon * (2.0 * inv_r12 - inv_r6) / r2
    force_vec = coef[:, np.newaxis] * r_ij

    forces = np.zeros_like(positions)
    for k in range(3):
        forces[:, k] = np.bincount(j, weights=force_vec[:, k], minlength=n) \
                     - np.bincount(i, weights=force_vec[:, k], minlength=n)  # Newton's 3rd law
    return forces
