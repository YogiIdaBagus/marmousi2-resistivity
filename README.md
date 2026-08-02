# Marmousi2-Res: Multi-Saturation Resistivity Extension to the Marmousi2 Model

Physically consistent resistivity models derived from the Marmousi2 elastic model, making joint seismic-EM inversion research and CSEM benchmarking possible. Includes pre-computed data, Python scripts for the full workflow, and multiple saturation scenarios.

**Paper:** Accepted in *Applied Computing and Geosciences* (Elsevier). DOI will be added upon publication.

**Zenodo archive:** [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21754423.svg)](https://doi.org/10.5281/zenodo.21754423)

## Overview

This repository contains both the **data** and the **code** for the Marmousi2-Res dataset:

1. **Back-calculate rock physics parameters** (porosity, frame moduli) from the Marmousi2 elastic model using Gassmann--density back-calculation
2. **Compute resistivity** using Archie's equation with temperature-corrected brine resistivity
3. **Generate multiple saturation scenarios** (Sw = 15%, 30%, 50%, 70%, 85%, 100%) through Gassmann fluid substitution
4. **Classify lithology** from elastic properties using a region growing algorithm (7 classes: shale, wet sand, gas sand, oil sand, water, marl, salt)
5. **Reproduce the sensitivity analysis** showing resistivity is ~263x more sensitive than Vp for saturation discrimination

## Installation

```bash
pip install -r requirements.txt
```

Dependencies: NumPy, SciPy, Matplotlib, Pandas.

## Repository Structure

```
├── data/                                 # Input data
│   ├── FINAL_HORIZONS_GX2.csv           # Horizon picks with X/Z coordinates and RGB colors
│   └── layers_properties.csv            # Layer definitions (rock type, fluid, Archie params)
│
├── scripts/                              # Processing scripts
│   ├── 1_plot_zones.py                  # Lithology classification from SEGY files
│   ├── 2_simulate_reservoir_scenarios.py # Forward modeling at multiple saturations
│   ├── 3_plot_scenarios.py              # Scenario visualization
│   ├── back_calculate.py                # Back-calculation of porosity and frame modulus
│   ├── sensitivity_comparison.py        # VP vs AI vs resistivity sensitivity analysis
│   └── csem_detectability/              # 1D CSEM detectability check (see its own README)
│
├── output/                               # Pre-computed outputs
│   ├── classification_zone.npz          # Pixel-level lithology classification (7 classes, 10 HC zones)
│   └── scenarios/                       # Saturation scenario grids
│       ├── scenario_sw15.npz            # Sw = 15%
│       ├── scenario_sw30.npz            # Sw = 30% (Martin 2006 baseline)
│       ├── scenario_sw50.npz            # Sw = 50%
│       ├── scenario_sw70.npz            # Sw = 70%
│       ├── scenario_sw85.npz            # Sw = 85%
│       ├── scenario_sw100.npz           # Sw = 100% (fully water-saturated)
│       ├── scenario_moderate_sw30g_sw50o.npz  # Split: Sw=30% gas, 50% oil (moderate)
│       └── scenario_economic_sw20g_sw40o.npz # Split: Sw=20% gas, 40% oil (economic)
│
├── tables/                               # Derived lookup tables
│   ├── zone_properties.csv              # Per-zone porosity, frame moduli (from back_calculate.py)
│   ├── zone_properties.txt              # Detailed rock physics report
│   └── fluid_substitution_table.csv      # HC fluid properties per zone
│
├── README.md                             # This file
├── README_data.md                        # Data format documentation
├── LICENSE                               # MIT License
└── requirements.txt                      # Python dependencies
```

## Quick Start (Data Only)

If you just want to use the pre-computed data, no additional downloads are needed:

```python
import numpy as np

# Load a saturation scenario
data = np.load('output/scenarios/scenario_sw30.npz')
vp = data['vp']                    # P-wave velocity (m/s)
vs = data['vs']                    # S-wave velocity (m/s)
rho = data['density']              # Bulk density (g/cm3)
resistivity = data['resistivity']  # Resistivity (ohm-m)
x = data['x_coords']              # Horizontal coordinates (m)
z = data['z_coords']              # Depth coordinates (m)

print(f"Grid shape: {vp.shape}")
print(f"Vp range: {vp.min():.0f} - {vp.max():.0f} m/s")
print(f"Rt range: {resistivity.min():.2f} - {resistivity.max():.2f} ohm-m")

# Load lithology classification
cls = np.load('output/classification_zone.npz')
zone_mask = cls['zone_mask']

# Load zone properties
import pandas as pd
zones = pd.read_csv('tables/zone_properties.csv')
print(zones[['ID', 'Type', 'Depth_m', 'Phi']])
```

See [README_data.md](README_data.md) for full file format documentation.

## Running the Scripts

All scripts use `__file__`-relative paths and can be run from any directory.

**Scripts 2 and 3** work directly with the pre-computed data included in this repository — no additional downloads needed:

```bash
python scripts/2_simulate_reservoir_scenarios.py   # Generate saturation scenarios
python scripts/3_plot_scenarios.py                 # Visualize scenarios
```

**Script 1** requires the original Marmousi2 SEGY files to regenerate the lithology classification. Download from the University of Houston Allied Geophysical Laboratory:
https://wiki.seg.org/wiki/AGL_Elastic_Marmousi

Place them in `data/`:
- `MODEL_P-WAVE_VELOCITY_1.25m.segy`
- `MODEL_S-WAVE_VELOCITY_1.25m.segy`
- `MODEL_DENSITY_1.25m.segy`

Then run:
```bash
python scripts/1_plot_zones.py     # Lithology classification → output/classification_zone.npz
```

### Paper Reproducibility (Optional)

The remaining scripts reproduce the analysis presented in the paper:

```bash
python scripts/back_calculate.py       # Rock physics back-calculation → tables/zone_properties.csv
python scripts/sensitivity_comparison.py  # Vp vs resistivity sensitivity analysis
```

## Hydrocarbon Zones

| Zone | Type | Depth (m) | Porosity (%) | K_frame (GPa) |
|------|------|-----------|-------------|----------------|
| A    | Gas  | 1080      | 40.9        | 0.91           |
| B    | Oil  | 1700      | 40.0        | 3.02           |
| C1   | Gas  | 1250      | 36.3        | 3.21           |
| C2   | Gas  | 1300      | 32.4        | 4.82           |
| C3   | Gas  | 1150      | 38.6        | 2.50           |
| C4   | Gas  | 1900      | 25.0        | 8.49           |
| D1   | Oil  | 1900      | 23.5        | 9.11           |
| D2   | Oil  | 1900      | 23.5        | 9.11           |
| E1   | Gas  | 3000      | 11.6        | 17.98          |
| E2   | Oil  | 3050      | 10.7        | 19.07          |

## Key Result

Resistivity is ~263x more sensitive than P-wave velocity for distinguishing sub-economic (30% Shc) from economic (70% Shc) accumulations. This advantage holds across all depths (1080-3050 m) and porosities (10.7-40.9%).

## Citation

To cite the dataset:

> Yogi, I. B. S., Hermana, M., Soleimani, H., Kannan, S., Baskaran, V., & Mousa, A. (2026). *Marmousi2-Res: Multi-Saturation Resistivity Extension to the Marmousi2 Model* (Version v1.0.0) [Dataset]. Zenodo. https://doi.org/10.5281/zenodo.21754423

The DOI above always resolves to the most recent version. The accompanying paper is accepted in *Applied Computing and Geosciences* (Elsevier); its citation will be added upon publication.

## License

Code: MIT License (see [LICENSE](LICENSE))

Data: CC BY 4.0

Exception: `scripts/csem_detectability/dipole1d/` contains the Dipole1D 1D CSEM forward-modelling code, Copyright 2007–2009 Kerry Key (Scripps Institution of Oceanography), distributed under the GNU GPL v3 or later. See `scripts/csem_detectability/README.md` for details. The data products and all other scripts do not depend on it.

## Acknowledgments

We thank Gary S. Martin, Robert Wiley, and Kurt J. Marfurt, and the University of Houston Allied Geophysical Laboratories, for creating the Marmousi2 elastic model and making it publicly available (Martin, G. S., Wiley, R., and Marfurt, K. J., 2006, *Marmousi2: An elastic upgrade for Marmousi*, The Leading Edge, 25(2), 156–166).

We thank Kerry Key for making the Dipole1D 1D CSEM forward-modelling code openly available (Key, K., 2009, *1D inversion of multicomponent, multifrequency marine CSEM data*, Geophysics 74(2), F9–F20). Dipole1D is used for the CSEM detectability analysis (paper Section 4.3) and is redistributed in `scripts/csem_detectability/dipole1d/` under its GPL-3 license.
