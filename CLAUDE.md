# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

simMD is a small molecular dynamics engine in Python. The importable package is `minimd` (in `src/minimd/`, src layout). The project is built around clean design, testability, and performance-aware implementation.

## Commands

```bash
pip install -e ".[dev]"          # editable install + numpy, pytest, matplotlib
# extras: [test] = pytest, [experiments] = matplotlib, [dev] = both

pytest                           # run all tests (~40 s, mostly the 864/256-particle MD runs)
pytest -m "not slow"             # skip the MD runs (~1 s)
pytest tests/test_forces.py      # one file
pytest tests/test_integrator.py::test_euler_integrator_constant_force   # one test

python experiments/energy_drift.py     # Euler vs. Velocity Verlet energy drift plot
python experiments/validate_liquid.py  # NVT vs NIST U and P, triple-point g(r); figures -> experiments/figures/ (a few min)
```

Tests and experiments import `minimd`, so they only work after the editable install (or with `PYTHONPATH=src`).

## Architecture

The data flow is: `ParticleSystem` holds state, a force function computes forces from positions, an integrator advances the state, and `Simulation` runs the loop.

- **`system.ParticleSystem`**: holds `positions` (N,3), `velocities` (N,3) and `masses` (N,) as float arrays, and computes `kinetic_energy()`. Integrators change these arrays **in place**.
- **Force functions** (`forces.lennard_jones_forces`): `positions -> forces (N,3)`. Any callable with this signature can be passed as `force_fn` to `Simulation`. LJ functions take optional `box` (cubic periodic side length, minimum image) and `cutoff`. Bind them with `functools.partial(lennard_jones_forces, box=L, cutoff=2.5)`. Both default to `None`, which means the old behavior: no PBC and all pairs.
- **Potential energy** (`potential_energy.lennard_jones_potential`) is separate from forces. If you change the LJ parameters or form, keep the two consistent. `energy.total_energy(system, **lj_params)` adds KE and LJ PE. Pass it the same `box`/`cutoff` as the forces, or the energy won't match the dynamics. With a cutoff, the potential is truncated and shifted by default (`shift=True`), so it stays continuous at rc and energy is conserved.
- **Integrator protocol**: every integrator has `step(system, forces, dt, force_fn) -> forces`. It takes the current forces and returns the forces at the new positions, so `Simulation.run` can pass them into the next step without computing forces twice. `VelocityVerletIntegrator` needs `force_fn`. `EulerIntegrator` treats `force_fn` as optional: without it, it returns the input forces, which is only valid for a single standalone step. New integrators must follow this signature.
- **Thermostats** (`thermostats.py`) follow the same integrator protocol, so they plug into `Simulation`. `BerendsenThermostat(integrator, temperature, tau)` wraps any integrator and rescales velocities after each step. Use it for equilibration only, because it does not give canonical fluctuations. `NoseHooverIntegrator(temperature, tau)` is velocity Verlet plus a single NH thermostat (Trotter split, Q = g·T0·tau², g = 3N−3). It stores `xi`/`eta`, so use one instance per trajectory. Its conserved quantity is `total_energy(...) + nh.extended_energy_term(system)`.
- **Observables** (`observables.py`): `radial_distribution(positions or (F,N,3) frames, box)`, `pressure(system, box, cutoff=...)` = ρT + W/3V using `forces.lennard_jones_virial` (shares `_lj_force_over_r` with the forces), `lj_tail_corrections(density, rc)`, and `truncation_shift_energy` (shifted → plain truncated energy) for comparing with literature that uses truncation + LRC.
- **`Simulation.run(steps, dt)`** computes the initial forces again on every call. Experiments call `run(k, dt)` in a loop so they can sample energy every k steps.

Notes:
- **`initialization`**: `fcc_lattice(n_cells, density)` returns `(positions, box)` with 4·n_cells³ particles and L = (N/ρ)^(1/3). `maxwell_boltzmann_velocities` sets zero total momentum and the exact target T. `temperature` uses 3N−3 degrees of freedom.
- The standard bulk setup (tests and experiment) is 864 particles (6³ FCC cells), ρ*=0.8442, T*=0.728, rc=2.5σ, dt=0.005, giving L ≈ 10.08σ. Starting from a lattice, T falls to about 0.39 as the crystal melts. That's expected, not a bug.
- `EulerIntegrator` is semi-implicit (symplectic) Euler, not explicit Euler. Its energy stays bounded but fluctuates far more than Velocity Verlet's.
- LJ pairs are vectorized over all unique i<j pairs (O(N²) memory and time, ~35 ms per force call at N=864), with `np.bincount` accumulation. There's no neighbor or cell list yet. Pairs with r == 0 are skipped. `cutoff > box/2` raises an error. `tests/test_periodic_lj.py` keeps a plain double-loop reference implementation to check the vectorized code against.
- Units are reduced LJ units (epsilon = sigma = mass = 1 by default).
- `experiments/` holds analysis scripts and is kept separate from `src/` on purpose. Put new studies there, not in the package.
- Never change physics without a test 
