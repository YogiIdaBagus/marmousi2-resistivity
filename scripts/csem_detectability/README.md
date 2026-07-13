# 1D CSEM detectability analysis

Reproduces the CSEM detectability analysis and figure of the Marmousi2-Res
paper (Section 4.3 / Fig. 7): per-zone normalized inline electric-field
anomalies computed with 1D forward modelling on resistivity columns extracted
from the released grids.

## Licensing — please read

This subfolder mixes two licenses:

- `dipole1d/` contains the **Dipole1D** 1D CSEM forward-modelling code,
  Copyright 2007–2009 **Kerry Key** (Scripps Institution of Oceanography),
  distributed under the **GNU General Public License v3 or later** (see the
  headers in the `.f90` files). It is vendored here unmodified, for
  reproducibility. Reference: Key, K. (2009), *1D inversion of multicomponent,
  multifrequency marine CSEM data*, Geophysics 74(2), F9–F20.
- The Python script in this folder (`detectability_analysis.py`) is part of
  Marmousi2-Res and is MIT-licensed like the rest of the repository. Note that
  when linked against the compiled Dipole1D extension, the combined work is
  governed by the GPL-3.

The rest of the Marmousi2-Res repository (all data-generation scripts and data
products) does not depend on this folder in any way.

## Build

Requires `gfortran` and NumPy (f2py, meson backend on Python ≥ 3.12):

```bash
cd dipole1d
f2py -c FilterModules.f90 dipole1d.f90 dipole1d_wrapper.f90 -m dipole1d --f90flags='-O3 -fPIC'
mv dipole1d.cpython-*.so ..
```

## Run

From this folder, after the scenario grids exist in `../../output/scenarios/`:

```bash
python detectability_analysis.py   # prints skin depths + per-zone anomalies,
                                    # writes detectability_results.npz and
                                    # csem_detectability.png (paper Fig. 7)
```

Geometry: inline horizontal electric dipole 30 m above the seafloor
(450 m water depth), seafloor receivers at 0.5–12 km offset, 0.25 and 1 Hz.
For each target zone, only that zone's grid rows are hydrocarbon-charged
(Sw = 30%) relative to the fully water-saturated (Sw = 100%) column, so each
curve isolates a single reservoir.
