# Marmousi2-Res Data Format Documentation

Detailed documentation of the pre-computed data files included in this repository.

## Contents

### Classification File (`output/classification_zone.npz`)

Pixel-level lithology classification with the base Marmousi2 elastic properties on the full grid:

| Key | Shape | Type | Unit | Description |
|-----|-------|------|------|-------------|
| `vp_grid` | (2801, 13601) | float32 | m/s | P-wave velocity |
| `vs_grid` | (2801, 13601) | float32 | m/s | S-wave velocity |
| `density_grid` | (2801, 13601) | float32 | g/cm³ | Bulk density |
| `zone_mask` | (2801, 13601) | uint8 | - | Zone IDs (see table below) |
| `x_coords` | (13601,) | float32 | m | Horizontal coordinates (0–17000 m, 1.25 m spacing) |
| `z_coords` | (2801,) | float32 | m | Depth coordinates (0–3500 m, 1.25 m spacing) |
| `zone_class_ids` | dict | object | - | Mapping of hydrocarbon zone names to IDs (e.g. `{'A': 10, ...}`) |

`zone_mask` IDs — background lithology classes:

| ID | Class |
|----|-------|
| 1 | Shale |
| 2 | Wet sandstone |
| 3 | Seawater |
| 4 | Marl |
| 5 | Salt |

`zone_mask` IDs — granular hydrocarbon zones (A–E2):

| ID | Zone | Type |
|----|------|------|
| 10 | A | Gas |
| 11 | B | Oil |
| 12 | C1 | Gas |
| 13 | C2 | Gas |
| 14 | C3 | Gas |
| 15 | C4 | Gas |
| 16 | D1 | Oil |
| 17 | D2 | Oil |
| 18 | E1 | Gas |
| 19 | E2 | Oil |

### Scenario Files (`output/scenarios/`)

Uniform water saturation applied to all hydrocarbon zones:

| File | Sw | Shc | Description |
|------|-----|------|-------------|
| `scenario_sw15.npz` | 15% | 85% | High hydrocarbon saturation |
| `scenario_sw30.npz` | 30% | 70% | Martin (2006) baseline |
| `scenario_baseline_sw30.npz` | 30% | 70% | **Martin (2006) baseline** (alias) |
| `scenario_sw50.npz` | 50% | 50% | Intermediate |
| `scenario_sw70.npz` | 70% | 30% | Sub-economic threshold |
| `scenario_sw85.npz` | 85% | 15% | Low hydrocarbon saturation |
| `scenario_sw100.npz` | 100% | 0% | Fully water-saturated |
| `scenario_moderate_sw30g_sw50o.npz` | Gas:30%, Oil:50% | Gas:70%, Oil:50% | Split-saturation moderate |
| `scenario_economic_sw20g_sw40o.npz` | Gas:20%, Oil:40% | Gas:80%, Oil:60% | Split-saturation economic |

Each `scenario_*.npz` contains:

| Key | Shape | Type | Unit | Description |
|-----|-------|------|------|-------------|
| `vp` | (nz, nx) | float32 | m/s | P-wave velocity |
| `vs` | (nz, nx) | float32 | m/s | S-wave velocity |
| `density` | (nz, nx) | float32 | g/cm3 | Bulk density |
| `resistivity` | (nz, nx) | float32 | ohm-m | Electrical resistivity |
| `x_coords` | (nx,) | float32 | m | Horizontal coordinates |
| `z_coords` | (nz,) | float32 | m | Depth coordinates |
| `zone_mask` | (nz, nx) | uint8 | - | Zone IDs (same scheme as `classification_zone.npz`) |
| `Sw_gas` | scalar | float32 | - | Water saturation for gas zones |
| `Sw_oil` | scalar | float32 | - | Water saturation for oil zones |
| `scenario_name` | string | - | - | Scenario identifier |

### Zone Properties (`tables/zone_properties.csv`)

Columns: ID, Type, Depth_m, Temp_C_backcalc, Pressure_MPa, Phi, K_frame_GPa, Mu_frame_GPa, K_mat_GPa, Rho_mat_gcc, Vp_obs_ms, Vp_pred_ms, Misfit

### Hydrocarbon Zones

| Zone | Type | Depth (m) | Porosity (%) | K_frame (GPa) | K_mineral (GPa) |
|------|------|-----------|-------------|----------------|-----------------|
| A | Gas | 1080 | 40.9 | 0.91 | 12.2 |
| B | Oil | 1700 | 40.0 | 3.02 | 9.9 |
| C1 | Gas | 1250 | 36.3 | 3.21 | 21.0 |
| C2 | Gas | 1300 | 32.4 | 4.82 | 23.4 |
| C3 | Gas | 1150 | 38.6 | 2.50 | 19.4 |
| C4 | Gas | 1900 | 25.0 | 8.49 | 26.2 |
| D1 | Oil | 1900 | 23.5 | 9.11 | 26.2 |
| D2 | Oil | 1900 | 23.5 | 9.11 | 26.2 |
| E1 | Gas | 3000 | 11.6 | 17.98 | 33.4 |
| E2 | Oil | 3050 | 10.7 | 19.07 | 33.4 |

## Grid Information

- Coordinate system: X (horizontal, meters), Z (depth, meters, positive downward)
- Grid spacing: 1.25 m in both directions
- Region of interest extracted from the full Marmousi2 model

## Original Marmousi2 Data

The original elastic model (Vp, Vs, density) is available from:
University of Houston Allied Geophysical Laboratory
https://wiki.seg.org/wiki/AGL_Elastic_Marmousi

This dataset complements rather than replaces the original Marmousi2 model.
