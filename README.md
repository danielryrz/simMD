## Overview
simMDis a small molecular dynamics engine written in Python, built with a focus on clean software design, testability, and performance-aware implementation.
## Design Goals
The first step is to compare energy conservation using Euler Integrator and Verlet Integrator on FCC structure. 

The main aim is to provide estimates of the LJ potentials, based on the FCC geometry. 
A good video of [Face Centered Cubic Crystal Structure](https://youtu.be/GSPVC34ijIA?si=IDZJOBnrGUcHUmJt).

## Validation
`python experiments/validate_liquid.py` runs NVT MD (Berendsen equilibration, then Nosé–Hoover production) and compares it with the
[NIST SRSW Lennard-Jones benchmark](https://mmlapps.nist.gov/srs/LJ_PURE/mc.htm) (NVT MC, N = 500, T* = 0.85, rc = 3σ, truncated + long-range corrections).
The truncated-and-shifted MD energy is converted to the plain truncated one before tail corrections are added.

| ρ* | U/N simMD | U/N NIST | P simMD | P NIST |
|---|---|---|---|---|
| 0.82 | −5.7921 ± 0.0018 | −5.7947 ± 0.0006 | 0.563 ± 0.010 | 0.554 ± 0.004 |
| 0.86 | −6.0274 ± 0.0028 | −6.0305 ± 0.0024 | 1.273 ± 0.016 | 1.266 ± 0.014 |

Energies agree to 0.05 %, pressures within one combined error bar (simMD errors from block averages over 6000 steps).

At the triple point (N = 864, ρ* = 0.8442, T* = 0.722, rc = 2.5) the first g(r) peak is at 1.08σ with height 3.0:

![g(r)](experiments/figures/g_of_r.png)

Kinetic temperature and Nosé–Hoover conserved energy (no drift, fluctuations < 5·10⁻⁴ ε per particle):

![thermostat](experiments/figures/thermostat.png)

The test suite also checks Velocity Verlet's dt² energy-error scaling, canonical temperature fluctuations under Nosé–Hoover, and the virial against −3V·dU/dV.

## Project Structure
## How to Run
## Testing
