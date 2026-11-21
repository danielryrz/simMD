from minimd.potential_energy import lennard_jones_potential


def total_energy(system, **lj_params):
    """
    Total energy (kinetic + Lennard-Jones potential) of the system.

    `lj_params` (epsilon, sigma, box, cutoff, shift) are passed to
    `lennard_jones_potential` and must match the ones used for the forces.
    """
    kinetic = system.kinetic_energy()
    potential = lennard_jones_potential(system.positions, **lj_params)
    return kinetic + potential
