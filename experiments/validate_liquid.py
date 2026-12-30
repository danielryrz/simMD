"""
Physics validation of minimd against literature values for the LJ liquid.

1. NIST benchmark (energy and pressure)
   Reference: NIST Standard Reference Simulation Website, LJ fluid, NVT Monte Carlo,
   https://mmlapps.nist.gov/srs/LJ_PURE/mc.htm
   N = 500, T* = 0.85, potential truncated at 3 sigma + standard long-range corrections,
   pressure from the virial. Quoted uncertainties are 1 standard deviation (block averages).

   minimd runs MD with the truncated-AND-SHIFTED potential, so the energy is
   converted to the plain truncated one (+ n_pairs(r<rc) V(rc)) and the standard
   tail corrections are added to both energy and pressure before comparing.

2. Triple-point liquid structure: g(r) at rho* = 0.8442, T* = 0.722, rc = 2.5,
   N = 864 (the standard bulk setup of this project).

Each run: FCC start -> Berendsen equilibration -> Nose-Hoover production.
Figures are written to experiments/figures/. Runtime: a few minutes.
"""
import functools
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from minimd.energy import total_energy
from minimd.forces import lennard_jones_forces
from minimd.initialization import fcc_lattice, maxwell_boltzmann_velocities, temperature
from minimd.integrators import VelocityVerletIntegrator
from minimd.observables import lj_tail_corrections, pressure, radial_distribution, truncation_shift_energy
from minimd.potential_energy import lennard_jones_potential
from minimd.simulation import Simulation
from minimd.system import ParticleSystem
from minimd.thermostats import BerendsenThermostat, NoseHooverIntegrator

FIGURES = Path(__file__).parent / "figures"

DT = 0.005
EQUILIBRATION_STEPS = 2000
PRODUCTION_STEPS = 6000
SAMPLE_EVERY = 20
N_BLOCKS = 5

# NIST SRSW, T* = 0.85, (rho*, U*, dU*, p*, dp*), copied from mc.htm
NIST_T = 0.85
NIST_CUTOFF = 3.0
NIST = [
    (0.82, -5.7947, 6.03e-4, 0.55355, 4.13e-3),
    (0.86, -6.0305, 2.38e-3, 1.2660, 1.36e-2),
]


def block_error(x, n_blocks=N_BLOCKS):
    """Standard error of the mean from block averages (handles correlated samples)."""
    blocks = np.array_split(np.asarray(x), n_blocks)
    means = np.array([b.mean() for b in blocks])
    return means.std(ddof=1) / np.sqrt(n_blocks)


def run_nvt(n_cells, density, target_t, cutoff, seed=42, sample_fn=None):
    """Equilibrate with Berendsen, then sample with Nose-Hoover. Returns a dict of time series."""
    positions, box = fcc_lattice(n_cells, density)
    masses = np.ones(len(positions))
    system = ParticleSystem(positions, maxwell_boltzmann_velocities(masses, target_t, rng=seed), masses)
    lj = dict(box=box, cutoff=cutoff)
    force_fn = functools.partial(lennard_jones_forces, **lj)

    Simulation(system, BerendsenThermostat(VelocityVerletIntegrator(), target_t, tau=0.1), force_fn).run(
        EQUILIBRATION_STEPS, DT
    )

    nh = NoseHooverIntegrator(target_t, tau=0.5)
    sim = Simulation(system, nh, force_fn)
    series = {"t": [], "T": [], "H": [], "frames": [], "extra": []}
    for k in range(PRODUCTION_STEPS // SAMPLE_EVERY):
        sim.run(SAMPLE_EVERY, DT)
        series["t"].append((k + 1) * SAMPLE_EVERY * DT)
        series["T"].append(temperature(system.velocities, system.masses))
        series["H"].append((total_energy(system, **lj) + nh.extended_energy_term(system)) / system.num_particles())
        series["frames"].append(system.positions.copy())
        if sample_fn is not None:
            series["extra"].append(sample_fn(system, box))
    series = {k: np.array(v) for k, v in series.items()}
    series["box"] = box
    return series


def nist_observables(system, box):
    """U/N and P for the truncated (unshifted) potential at 3 sigma, with tail corrections."""
    n = system.num_particles()
    density = n / box**3
    u_shifted = lennard_jones_potential(system.positions, box=box, cutoff=NIST_CUTOFF)
    u_trunc = u_shifted + truncation_shift_energy(system.positions, box, NIST_CUTOFF)
    u_tail, p_tail = lj_tail_corrections(density, NIST_CUTOFF)
    return u_trunc / n + u_tail, pressure(system, box, cutoff=NIST_CUTOFF) + p_tail


def plot_thermostat(ax_t, ax_h, series, label):
    ax_t.plot(series["t"], series["T"], label=label)
    ax_h.plot(series["t"], series["H"] - series["H"][0], label=label)


def main():
    FIGURES.mkdir(exist_ok=True)
    fig, (ax_t, ax_h) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)

    print(f"1) NIST benchmark: N = 500, T* = {NIST_T}, rc = {NIST_CUTOFF} (truncated + LRC)")
    print(f"{'rho':>6} {'U/N sim':>16} {'U/N NIST':>16} {'P sim':>16} {'P NIST':>16}")
    for rho, u_ref, du_ref, p_ref, dp_ref in NIST:
        s = run_nvt(n_cells=5, density=rho, target_t=NIST_T, cutoff=NIST_CUTOFF, sample_fn=nist_observables)
        u, p = s["extra"][:, 0], s["extra"][:, 1]
        print(
            f"{rho:6.3f} {u.mean():9.4f}+/-{block_error(u):.4f} {u_ref:9.4f}+/-{du_ref:.4f}"
            f" {p.mean():9.4f}+/-{block_error(p):.4f} {p_ref:9.4f}+/-{dp_ref:.4f}"
        )
        print(
            f"       rel. error U: {(u.mean() - u_ref) / abs(u_ref):+.2%},"
            f" P: {(p.mean() - p_ref) / abs(p_ref):+.2%},"
            f" <T> = {s['T'].mean():.4f}, NH energy drift = {np.ptp(s['H']):.1e} /particle"
        )
        plot_thermostat(ax_t, ax_h, s, f"rho = {rho}, T0 = {NIST_T}")

    print("\n2) Triple-point liquid: N = 864, rho* = 0.8442, T* = 0.722, rc = 2.5")
    s = run_nvt(n_cells=6, density=0.8442, target_t=0.722, cutoff=2.5)
    plot_thermostat(ax_t, ax_h, s, "rho = 0.8442, T0 = 0.722")
    r, g = radial_distribution(s["frames"][::5], s["box"], n_bins=250)
    peak = np.argmax(g)
    tail = r > 0.8 * r[-1]
    print(f"   first peak at r = {r[peak]:.3f} sigma, g = {g[peak]:.2f}  (literature: ~1.09 sigma, ~3.0)")
    print(f"   mean g(r) for r > {0.8 * r[-1]:.2f} sigma: {g[tail].mean():.3f}  (should be ~1)")
    print(f"   <T> = {s['T'].mean():.4f}, NH energy drift = {np.ptp(s['H']):.1e} /particle")

    ax_t.set_ylabel("T*")
    ax_h.set_ylabel("NH conserved energy change per particle")
    ax_h.set_xlabel("time (reduced units)")
    ax_t.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "thermostat.png", dpi=150)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(r, g)
    ax.axhline(1.0, color="grey", lw=0.8)
    ax.set_xlabel("r (sigma)")
    ax.set_ylabel("g(r)")
    ax.set_title("LJ liquid, N = 864, rho* = 0.8442, T* = 0.722")
    fig.tight_layout()
    fig.savefig(FIGURES / "g_of_r.png", dpi=150)
    print(f"\nFigures written to {FIGURES}")


if __name__ == "__main__":
    main()
