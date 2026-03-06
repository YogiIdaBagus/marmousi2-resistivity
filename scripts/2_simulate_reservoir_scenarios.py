"""
Reservoir Saturation Simulation Script

Simulates reservoir property changes at different water saturations and saves
full-grid models (.npz) with Vp, Vs, density, and resistivity.

Key feature: Gas and oil zones use DIFFERENT water saturations.
- Gas zones: lower Sw (gas displaces water more efficiently due to low viscosity)
- Oil zones: higher Sw (oil has higher residual water saturation)

This script:
1. Loads zone indices from classification_zone.npz
2. Uses zone properties (K_frame, mu_frame, K_mat, phi) from back-calculation
3. Calculates fluid properties at different depths using Batzle-Wang
4. Applies Gassmann forward modeling to get Vp, Vs, density
5. Applies Archie's equation for resistivity
6. Saves full-grid models as .npz files

References:
- Constable, S. (2010). Ten years of marine CSEM for hydrocarbon exploration.
- Batzle, M., & Wang, Z. (1992). Seismic properties of pore fluids.
- Archie, G.E. (1942). The electrical resistivity log.
"""

import numpy as np
import os
import csv

# Paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
OUTPUT_DIR = os.path.join(PROJECT_DIR, 'output')
SCENARIO_DIR = os.path.join(OUTPUT_DIR, 'scenarios')
TABLES_DIR = os.path.join(PROJECT_DIR, 'tables')

# =============================================================================
# CONFIGURATION
# =============================================================================

# Economic saturation scenarios: (Sw_gas, Sw_oil)
# Gas has lower Sw because gas displaces water more efficiently
# Oil has higher Sw due to higher viscosity and wettability effects
SCENARIOS = {
    'economic_sw20g_sw40o': {'Sw_gas': 0.20, 'Sw_oil': 0.40},  # economic: 80% gas, 60% oil
    'moderate_sw30g_sw50o': {'Sw_gas': 0.30, 'Sw_oil': 0.50},  # moderate: 70% gas, 50% oil
}

# Uniform Sw scenarios for dataset release (same Sw for gas and oil zones)
UNIFORM_SCENARIOS = {
    'sw15':  {'Sw_gas': 0.15, 'Sw_oil': 0.15},   # 85% HC
    'sw30':  {'Sw_gas': 0.30, 'Sw_oil': 0.30},   # 70% HC (Martin baseline)
    'sw50':  {'Sw_gas': 0.50, 'Sw_oil': 0.50},   # 50% HC
    'sw70':  {'Sw_gas': 0.70, 'Sw_oil': 0.70},   # 30% HC
    'sw85':  {'Sw_gas': 0.85, 'Sw_oil': 0.85},   # 15% HC
    'sw100': {'Sw_gas': 1.00, 'Sw_oil': 1.00},   # Fully wet
}

# Baseline scenario (from Martin 2006)
BASELINE_SW = 0.30  # Martin's original Sw for all HC zones

# =============================================================================
# CONSTANTS
# =============================================================================

SURFACE_TEMP_C = 20.0
TEMP_GRADIENT_C_PER_M = 0.025  # 25 C/km

WATER_DENSITY_G_CC = 1.01
PORE_PRESSURE_GRADIENT_MPA_PER_M = (WATER_DENSITY_G_CC * 1000 * 9.81) / 1e6

R_GAS_CONSTANT = 8.314  # J/(mol K)

# Archie parameters
ARCHIE_M = 2.0
ARCHIE_A = 1.0
ARCHIE_N = 2.0

# Reference brine resistivity
RW_REF = 0.311  # ohm-m at 15C, 35000 ppm NaCl

# Zone class IDs in classification_zone.npz
ZONE_CLASS_IDS = {
    'A': 10, 'B': 11, 'C1': 12, 'C2': 13, 'C3': 14, 'C4': 15,
    'D1': 16, 'D2': 17, 'E1': 18, 'E2': 19
}

# Non-HC class mapping (from classification_zone.npz)
NON_HC_CLASSES = {
    1: 'shale',
    2: 'wet sand',
    3: 'water',
    4: 'marl',
    5: 'salt',
}

# Shale resistivity parameters
SHALE_RSHALLOW = 1.0  # ohm-m
SHALE_RDEEP = 2.0     # ohm-m
SHALE_ZREF = 3500.0   # m

# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def celsius_to_kelvin(c):
    return c + 273.15

def get_temperature_at_depth(depth_m):
    return SURFACE_TEMP_C + TEMP_GRADIENT_C_PER_M * depth_m

def get_pressure_at_depth(depth_m):
    return depth_m * PORE_PRESSURE_GRADIENT_MPA_PER_M

# =============================================================================
# FLUID PROPERTY FUNCTIONS (Batzle & Wang 1992)
# =============================================================================

def calc_brine_properties(temp_c, pressure_mpa, salinity_ppm=35000):
    """Calculate Brine Density (g/cc) and Bulk Modulus (GPa)."""
    T = temp_c
    P = pressure_mpa
    S = salinity_ppm / 1e6

    rho_w = (1.0 + 1e-6 * (-80*T - 3.3*T**2 + 0.00175*T**3 + 489*P
             - 2*T*P + 0.016*T**2*P - 1.3e-5*T**3*P
             - 0.333*P**2 - 0.002*T*P**2))

    rho_brine = (rho_w + S * (0.668 + 0.44*S + 1e-6 * (300*P - 2400*P*S
                + T*(80 + 3*T - 3300*S - 13*P + 47*P*S))))

    w = np.array([
        [1402.85, 4.871, -0.04783, 1.487e-4, -2.197e-7],
        [1.524, -0.0111, 2.747e-4, -6.503e-7, 7.987e-10],
        [3.437e-3, 1.739e-4, -2.135e-6, -1.455e-8, 5.230e-11],
        [-1.197e-5, -1.628e-6, 1.237e-8, 1.327e-10, -4.614e-13]
    ])

    v_w = 0.0
    for i in range(4):
        for j in range(5):
            v_w += w[i, j] * (T**j) * (P**i)

    v_brine = (v_w + S * (1170 - 9.6*T + 0.055*T**2 - 8.5e-5*T**3 + 2.6*P
               - 0.0029*T*P - 0.0476*P**2)
               + S**1.5 * (780 - 10*P + 0.16*P**2) - 1820*S**2)

    k_brine_gpa = rho_brine * (v_brine**2) / 1e6
    return rho_brine, k_brine_gpa


def calc_z_factor(T_pr, P_pr):
    E = 0.109 * (3.85 - T_pr)**2 * np.exp(-(0.45 + 8*(0.56 - 1/T_pr)**2) * P_pr**1.2 / T_pr)
    Z = (0.03 + 0.00527 * (3.5 - T_pr)**3) * P_pr \
        + (0.642*T_pr - 0.007*T_pr**4 - 0.52) + E
    return max(Z, 0.3)


def calc_gas_properties(temp_c, pressure_mpa, specific_gravity=0.6):
    """Calculate Gas Density (g/cc) and Bulk Modulus (GPa)."""
    T = temp_c
    P = pressure_mpa
    G = specific_gravity

    T_pc = 94.72 + 170.75*G - 30.95*G**2
    P_pc = 4.892 - 0.4048*G

    T_pr = celsius_to_kelvin(T) / T_pc
    P_pr = P / P_pc

    Z = calc_z_factor(T_pr, P_pr)
    Z = max(min(Z, 1.5), 0.3)

    M_gas = 28.8 * G
    T_K = celsius_to_kelvin(T)
    rho_gas = P * M_gas / (Z * R_GAS_CONSTANT * T_K)

    gamma_0 = (0.85 + 5.6/(P_pr + 2) + 27.1/(P_pr + 3.5)**2
               - 8.7 * np.exp(-0.65*(P_pr + 1)))

    dP = 0.01
    Z_plus = calc_z_factor(T_pr, P_pr + dP)
    Z_minus = calc_z_factor(T_pr, P_pr - dP)
    dZ_dPpr = (Z_plus - Z_minus) / (2 * dP)

    f = P_pr / Z * dZ_dPpr
    K_gas = P * gamma_0 / (1 - f) / 1000
    K_gas = max(K_gas, P / 1000 * 0.8)

    return rho_gas, K_gas


def calc_oil_properties(temp_c, pressure_mpa, api=30, gor_ratio=500, gas_grav=0.6):
    """Calculate Oil Density (g/cc) and Bulk Modulus (GPa)."""
    T = temp_c
    P = pressure_mpa
    G = gas_grav
    Rs = gor_ratio

    rho_0 = 141.5 / (api + 131.5)
    Rs_max = 2.03 * G * (P * np.exp(4.12/G - 0.00377*T))**1.205 if P > 0 else 0
    Rs_eff = min(Rs, Rs_max) if Rs_max > 0 else Rs

    rho_p = rho_0 / ((1 + 0.001*Rs_eff)**0.5)

    T_F = T * 9/5 + 32
    B0 = 0.972 + 0.00038 * (2.4*Rs_eff * np.sqrt(G/rho_0) + T_F + 17.8)**1.175

    rho_s = (rho_0 + 0.0012 * G * Rs_eff) / B0
    rho_oil = rho_s + (0.00277*P - 1.71e-7*P**3) * (rho_s - 1.15)**2 + 3.49e-4*P

    v_p = 2096 * np.sqrt(rho_p / (2.6 - rho_p)) - 3.7*T + 4.64*P + 0.0115 * (4.12/G - 0.00377*T - 1) * T * P
    if Rs_eff > 0:
        v_oil = v_p * (1 - 0.0001 * Rs_eff)
    else:
        v_oil = v_p
    v_oil = max(v_oil, 800)

    k_oil_gpa = rho_oil * (v_oil**2) / 1e6
    return rho_oil, k_oil_gpa


# =============================================================================
# FLUID MIXING MODELS
# =============================================================================

def reuss_fluid_modulus(Sw, K_w, K_hc):
    """Reuss (isostress) average for oil-water mixing."""
    if Sw <= 0:
        return K_hc
    if Sw >= 1:
        return K_w
    Shc = 1 - Sw
    return 1.0 / (Sw/K_w + Shc/K_hc)


def percolation_fluid_modulus(Sw, K_w, K_g, Sg_knee=0.06, slope=8.4093, decay=0.0614,
                               K_boost=1.14, boost_decay=0.01):
    """Percolation model for gas-water mixing (Constable 2010 Fig 4)."""
    if Sw <= 0:
        return K_g
    if Sw >= 1:
        return K_w   # no boost at pure brine: no gas present

    Sg = 1 - Sw
    effective_boost = 1 + (K_boost - 1) * np.exp(-Sg / boost_decay)
    K_water_eff = K_w * effective_boost

    K_voigt = Sw * K_water_eff + Sg * K_g
    K_reuss = 1.0 / (Sw/K_water_eff + Sg/K_g)

    if Sg < Sg_knee:
        f = slope * Sg
    else:
        f_at_knee = slope * Sg_knee
        f = 1 - (1 - f_at_knee) * np.exp(-(Sg - Sg_knee) / decay)

    f = min(max(f, 0), 1.0)
    K_fl = K_voigt * (1 - f) + K_reuss * f
    return K_fl


def calc_fluid_properties_at_depth(depth_m, fluid_type, Sw, gor=0):
    """Calculate mixed fluid properties at given depth and saturation."""
    temp_c = get_temperature_at_depth(depth_m)
    pressure_mpa = get_pressure_at_depth(depth_m)

    rho_brine, K_brine = calc_brine_properties(temp_c, pressure_mpa)

    if fluid_type.upper() == 'GAS':
        rho_hc, K_hc = calc_gas_properties(temp_c, pressure_mpa)
    else:
        rho_hc, K_hc = calc_oil_properties(temp_c, pressure_mpa, api=30, gor_ratio=gor)

    Shc = 1 - Sw
    rho_fluid_mix = Sw * rho_brine + Shc * rho_hc

    if fluid_type.upper() == 'GAS':
        K_fluid_mix = percolation_fluid_modulus(Sw, K_brine, K_hc)
    else:
        K_fluid_mix = reuss_fluid_modulus(Sw, K_brine, K_hc)

    return rho_fluid_mix, K_fluid_mix, rho_brine, K_brine


# =============================================================================
# ROCK PHYSICS
# =============================================================================

def gassmann_forward(K_frame, mu_frame, K_mat, phi, K_fluid, rho_fluid, rho_mat):
    """Gassmann equation: returns Vp (m/s), Vs (m/s), rho_bulk (g/cc)."""
    rho_bulk = (1 - phi) * rho_mat + phi * rho_fluid

    if phi <= 0 or K_mat <= 0 or K_fluid <= 0:
        K_sat = K_frame
    else:
        numerator = (1 - K_frame/K_mat)**2
        denominator = phi/K_fluid + (1-phi)/K_mat - K_frame/K_mat**2
        if denominator <= 0:
            K_sat = K_frame
        else:
            K_sat = K_frame + numerator / denominator

    M = K_sat + 4.0/3.0 * mu_frame

    if M > 0 and rho_bulk > 0:
        Vp = np.sqrt(M / rho_bulk) * 1000  # m/s
    else:
        Vp = 0.0

    if mu_frame > 0 and rho_bulk > 0:
        Vs = np.sqrt(mu_frame / rho_bulk) * 1000  # m/s
    else:
        Vs = 0.0

    return Vp, Vs, rho_bulk


def archie_resistivity(phi, Sw, temp_c, m=ARCHIE_M, a=ARCHIE_A, n=ARCHIE_N):
    """Archie's equation with temperature-corrected brine resistivity."""
    if Sw <= 0:
        return np.inf

    T_ref = 15.0
    Rw_T = RW_REF * (T_ref + 21.5) / (temp_c + 21.5)

    F = a / phi**m
    Rt = F * Rw_T / Sw**n
    return Rt


# =============================================================================
# ZONE DATA LOADING
# =============================================================================

def load_marmousi_zones_from_csv():
    """Load zone properties from back_calculate.py output CSV."""
    zones = {}

    zone_csv_path = os.path.join(TABLES_DIR, 'zone_properties.csv')
    if not os.path.exists(zone_csv_path):
        raise FileNotFoundError(f"{zone_csv_path} not found, run back_calculate.py first")

    with open(zone_csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            zone_id = row['ID'].strip()
            zones[zone_id] = {
                'type': row['Type'].strip(),
                'depth': float(row['Depth_m']),
                'phi': float(row['Phi']),
                'K_frame': float(row['K_frame_GPa']),
                'mu_frame': float(row['Mu_frame_GPa']),
                'K_mat': float(row['K_mat_GPa']),
                'rho_mat': float(row['Rho_mat_gcc']),
                'gor': 0,
            }

    # Load GOR from fluid substitution table
    fluid_csv_path = os.path.join(TABLES_DIR, 'fluid_substitution_table.csv')
    if os.path.exists(fluid_csv_path):
        with open(fluid_csv_path, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                zone_id = row['ID'].strip()
                if zone_id in zones:
                    gor_str = row['Gas-oil ratio']
                    if '/' in gor_str:
                        zones[zone_id]['gor'] = float(gor_str.split('/')[1])

    return zones


def load_zone_classification():
    """Load zone classification with per-zone IDs."""
    path = os.path.join(OUTPUT_DIR, 'classification_zone.npz')
    data = np.load(path, allow_pickle=True)

    zone_mask = data['zone_mask']
    z_coords = data['z_coords']
    x_coords = data['x_coords']
    zone_class_ids = data['zone_class_ids'].item()

    return zone_mask, z_coords, x_coords, zone_class_ids


def load_background_grids():
    """Load original Vp, Vs, density grids from classification_zone.npz."""
    class_data = np.load(os.path.join(OUTPUT_DIR, 'classification_zone.npz'))
    return class_data['vp_grid'], class_data['vs_grid'], class_data['density_grid']


# =============================================================================
# BACKGROUND RESISTIVITY (for non-HC zones)
# =============================================================================

def calculate_background_resistivity(zone_mask, z_coords, x_coords, vp_grid, density_grid):
    """
    Calculate resistivity for non-HC background (shale, wet sand, water, marl, salt).
    Calculates Archie resistivity for non-HC lithologies (Sw=1.0).
    """
    nz, nx = zone_mask.shape
    resistivity = np.full((nz, nx), 1.5, dtype=np.float32)  # Default shale-like background

    Z, X = np.meshgrid(z_coords, x_coords, indexing='ij')
    temp_grid = get_temperature_at_depth(Z)

    # Brine resistivity at each depth
    T_ref = 15.0
    Rw_grid = RW_REF * (T_ref + 21.5) / (temp_grid + 21.5)

    for class_id, class_name in NON_HC_CLASSES.items():
        mask = (zone_mask == class_id)
        if not np.any(mask):
            continue

        if class_name == 'water':
            resistivity[mask] = 0.3  # seawater column: isothermal ~0.3 ohm-m (not geothermally corrected)

        elif class_name == 'salt':
            resistivity[mask] = 1000.0

        elif class_name == 'shale':
            Rsh = SHALE_RSHALLOW + (SHALE_RDEEP - SHALE_RSHALLOW) * np.clip(Z[mask] / SHALE_ZREF, 0, 1)
            resistivity[mask] = Rsh

        elif class_name == 'marl':
            # Marl: slightly higher than shale
            Rsh = 1.5 + (2.5 - 1.5) * np.clip(Z[mask] / SHALE_ZREF, 0, 1)
            # Simandoux blending with Vsh=0.5
            phi = np.clip((2.65 - density_grid[mask]) / (2.65 - 1.025), 0.01, 0.99)
            Rt_clean = ARCHIE_A * Rw_grid[mask] / (phi**ARCHIE_M)
            resistivity[mask] = 1.0 / (0.5/Rsh + 0.5/Rt_clean)

        elif class_name == 'wet sand':
            # Archie with Sw=1.0
            phi = np.clip((2.65 - density_grid[mask]) / (2.65 - 1.025), 0.01, 0.99)
            resistivity[mask] = ARCHIE_A * Rw_grid[mask] / (phi**ARCHIE_M)

    return resistivity


# =============================================================================
# SCENARIO SIMULATION
# =============================================================================

def simulate_scenario(scenario_name, Sw_gas, Sw_oil, zones, zone_mask, z_coords, x_coords,
                      vp_bg, vs_bg, density_bg, resistivity_bg):
    """
    Simulate a saturation scenario with different Sw for gas and oil zones.

    Returns full-grid arrays: vp, vs, density, resistivity
    """
    print(f"\n  Scenario: {scenario_name}")
    print(f"    Gas zones Sw = {Sw_gas:.2f} (Shc = {(1-Sw_gas)*100:.0f}%)")
    print(f"    Oil zones Sw = {Sw_oil:.2f} (Shc = {(1-Sw_oil)*100:.0f}%)")

    # Start from background
    vp_grid = vp_bg.copy()
    vs_grid = vs_bg.copy()
    density_grid = density_bg.copy()
    resistivity_grid = resistivity_bg.copy()

    Z, X = np.meshgrid(z_coords, x_coords, indexing='ij')

    for zone_id, zone_props in zones.items():
        class_id = ZONE_CLASS_IDS.get(zone_id)
        if class_id is None:
            continue

        mask = (zone_mask == class_id)
        n_cells = np.sum(mask)
        if n_cells == 0:
            continue

        # Select Sw based on fluid type
        fluid_type = zone_props['type']
        if fluid_type.upper() == 'GAS':
            Sw = Sw_gas
        else:
            Sw = Sw_oil

        phi = zone_props['phi']
        K_frame = zone_props['K_frame']
        mu_frame = zone_props['mu_frame']
        K_mat = zone_props['K_mat']
        rho_mat = zone_props['rho_mat']
        gor = zone_props['gor']

        # Get depths for this zone
        depths = Z[mask]

        # Calculate per-cell properties
        vp_vals = np.zeros(n_cells, dtype=np.float32)
        vs_vals = np.zeros(n_cells, dtype=np.float32)
        rho_vals = np.zeros(n_cells, dtype=np.float32)
        rt_vals = np.zeros(n_cells, dtype=np.float32)

        for i in range(n_cells):
            depth = depths[i]
            temp_c = get_temperature_at_depth(depth)

            # Fluid properties at this depth and saturation
            rho_fluid, K_fluid, _, _ = calc_fluid_properties_at_depth(
                depth, fluid_type, Sw, gor
            )

            # Gassmann forward modeling
            vp_vals[i], vs_vals[i], rho_vals[i] = gassmann_forward(
                K_frame, mu_frame, K_mat, phi, K_fluid, rho_fluid, rho_mat
            )

            # Archie resistivity
            rt_vals[i] = archie_resistivity(phi, Sw, temp_c)

        # Write into full grids
        vp_grid[mask] = vp_vals
        vs_grid[mask] = vs_vals
        density_grid[mask] = rho_vals
        resistivity_grid[mask] = rt_vals

        print(f"    Zone {zone_id:3s} ({fluid_type:3s}, Sw={Sw:.2f}): "
              f"Vp={vp_vals.mean():.0f}m/s, Vs={vs_vals.mean():.0f}m/s, "
              f"rho={rho_vals.mean():.3f}g/cc, Rt={rt_vals.mean():.1f}ohm-m  "
              f"[{n_cells} cells]")

    return vp_grid, vs_grid, density_grid, resistivity_grid


# =============================================================================
# MAIN
# =============================================================================

print("=" * 70)
print("RESERVOIR SATURATION SIMULATION")
print("  Gas and oil zones with DIFFERENT Sw")
print("=" * 70)

os.makedirs(SCENARIO_DIR, exist_ok=True)

# Load zone properties
print("\nLoading zone properties from CSV...")
zones = load_marmousi_zones_from_csv()
print(f"  Loaded {len(zones)} zones:")
for zone_id, props in zones.items():
    print(f"    {zone_id}: {props['type']}, depth={props['depth']}m, "
          f"phi={props['phi']:.3f}, GOR={props['gor']}")

# Load zone classification
print("\nLoading zone classification...")
zone_mask, z_coords, x_coords, zone_class_ids = load_zone_classification()
print(f"  Grid shape: {zone_mask.shape}")
print(f"  Depth range: {z_coords.min():.1f} - {z_coords.max():.1f} m")

# Count zone cells
print("\n  Zone cell counts:")
for zone_id in zones.keys():
    class_id = ZONE_CLASS_IDS.get(zone_id)
    if class_id:
        n = np.sum(zone_mask == class_id)
        print(f"    {zone_id}: {n:,} cells")

# Load background grids
print("\nLoading background property grids...")
vp_bg, vs_bg, density_bg = load_background_grids()
print(f"  Vp shape: {vp_bg.shape}")

# Calculate background resistivity
print("\nCalculating background resistivity...")
resistivity_bg = calculate_background_resistivity(
    zone_mask, z_coords, x_coords, vp_bg, density_bg
)
print(f"  Background Rt range: {resistivity_bg.min():.2f} - {resistivity_bg.max():.2f} ohm-m")

# Run scenarios
print("\n" + "=" * 70)
print("RUNNING SCENARIOS")
print("=" * 70)

all_results = {}

for scenario_name, sw_config in SCENARIOS.items():
    Sw_gas = sw_config['Sw_gas']
    Sw_oil = sw_config['Sw_oil']

    vp, vs, density, resistivity = simulate_scenario(
        scenario_name, Sw_gas, Sw_oil, zones,
        zone_mask, z_coords, x_coords,
        vp_bg, vs_bg, density_bg, resistivity_bg
    )

    all_results[scenario_name] = {
        'vp': vp,
        'vs': vs,
        'density': density,
        'resistivity': resistivity,
        'Sw_gas': Sw_gas,
        'Sw_oil': Sw_oil,
    }

    # Save individual scenario
    output_file = os.path.join(SCENARIO_DIR, f'scenario_{scenario_name}.npz')
    np.savez_compressed(
        output_file,
        vp=vp.astype(np.float32),
        vs=vs.astype(np.float32),
        density=density.astype(np.float32),
        resistivity=resistivity.astype(np.float32),
        x_coords=x_coords.astype(np.float32),
        z_coords=z_coords.astype(np.float32),
        zone_mask=zone_mask.astype(np.uint8),
        Sw_gas=np.float32(Sw_gas),
        Sw_oil=np.float32(Sw_oil),
        scenario_name=scenario_name,
    )
    file_size = os.path.getsize(output_file)
    print(f"  Saved: {output_file} ({file_size/1024/1024:.1f} MB)")

# Run uniform-Sw scenarios for dataset release
print("\n" + "=" * 70)
print("RUNNING UNIFORM Sw SCENARIOS (for dataset release)")
print("=" * 70)

for scenario_name, sw_config in UNIFORM_SCENARIOS.items():
    Sw_gas = sw_config['Sw_gas']
    Sw_oil = sw_config['Sw_oil']

    vp, vs, density, resistivity = simulate_scenario(
        scenario_name, Sw_gas, Sw_oil, zones,
        zone_mask, z_coords, x_coords,
        vp_bg, vs_bg, density_bg, resistivity_bg
    )

    if scenario_name == 'sw30':
        # keep the Martin-baseline arrays for the comparison summary below
        vp_base, vs_base = vp, vs
        density_base, rt_base = density, resistivity

    output_file = os.path.join(SCENARIO_DIR, f'scenario_{scenario_name}.npz')
    np.savez_compressed(
        output_file,
        vp=vp.astype(np.float32),
        vs=vs.astype(np.float32),
        density=density.astype(np.float32),
        resistivity=resistivity.astype(np.float32),
        x_coords=x_coords.astype(np.float32),
        z_coords=z_coords.astype(np.float32),
        zone_mask=zone_mask.astype(np.uint8),
        Sw_gas=np.float32(Sw_gas),
        Sw_oil=np.float32(Sw_oil),
        scenario_name=scenario_name,
    )
    file_size = os.path.getsize(output_file)
    print(f"  Saved: {output_file} ({file_size/1024/1024:.1f} MB)")

# Print comparison summary
print("\n" + "=" * 70)
print("COMPARISON SUMMARY: BASELINE vs ECONOMIC SCENARIOS")
print("=" * 70)

print(f"\n{'Zone':<5} {'Type':<4} {'phi':>5} | "
      f"{'Baseline Sw=0.30':^30} | "
      f"{'Economic (80/60)':^30}")
print(f"{'':5} {'':4} {'':5} | "
      f"{'Vp':>7} {'Vs':>7} {'rho':>6} {'Rt':>8} | "
      f"{'Vp':>7} {'Vs':>7} {'rho':>6} {'Rt':>8}")
print("-" * 100)

econ = all_results['economic_sw20g_sw40o']

for zone_id, props in zones.items():
    class_id = ZONE_CLASS_IDS.get(zone_id)
    if class_id is None:
        continue
    mask = (zone_mask == class_id)
    if not np.any(mask):
        continue

    fluid = props['type'][:3].upper()
    phi = props['phi']

    # Baseline values
    vp_b = vp_base[mask].mean()
    vs_b = vs_base[mask].mean()
    rho_b = density_base[mask].mean()
    rt_b = rt_base[mask].mean()

    # Economic values
    vp_e = econ['vp'][mask].mean()
    vs_e = econ['vs'][mask].mean()
    rho_e = econ['density'][mask].mean()
    rt_e = econ['resistivity'][mask].mean()

    print(f"{zone_id:<5} {fluid:<4} {phi:>5.3f} | "
          f"{vp_b:>7.0f} {vs_b:>7.0f} {rho_b:>6.3f} {rt_b:>8.1f} | "
          f"{vp_e:>7.0f} {vs_e:>7.0f} {rho_e:>6.3f} {rt_e:>8.1f}")

# Print the key contrast: E1 (gas) vs E2 (oil)
print("\n" + "-" * 70)
print("KEY RESULT: E1 (Gas) vs E2 (Oil) differentiation")
print("-" * 70)

for zone_id in ['E1', 'E2']:
    class_id = ZONE_CLASS_IDS.get(zone_id)
    mask = (zone_mask == class_id)
    if not np.any(mask):
        continue

    props = zones[zone_id]
    fluid = props['type']
    Sw_used = econ['Sw_gas'] if fluid.upper() == 'GAS' else econ['Sw_oil']

    rt_b = rt_base[mask].mean()
    rt_e = econ['resistivity'][mask].mean()
    vp_b = vp_base[mask].mean()
    vp_e = econ['vp'][mask].mean()

    print(f"  {zone_id} ({fluid}): Sw = {Sw_used:.2f}")
    print(f"    Baseline Rt = {rt_b:.1f} ohm-m  -> Economic Rt = {rt_e:.1f} ohm-m  "
          f"(ratio: {rt_e/rt_b:.2f}x)")
    print(f"    Baseline Vp = {vp_b:.0f} m/s   -> Economic Vp = {vp_e:.0f} m/s  "
          f"(change: {(vp_e-vp_b)/vp_b*100:+.1f}%)")

e1_mask = (zone_mask == ZONE_CLASS_IDS['E1'])
e2_mask = (zone_mask == ZONE_CLASS_IDS['E2'])
if np.any(e1_mask) and np.any(e2_mask):
    rt_e1 = econ['resistivity'][e1_mask].mean()
    rt_e2 = econ['resistivity'][e2_mask].mean()
    vp_e1 = econ['vp'][e1_mask].mean()
    vp_e2 = econ['vp'][e2_mask].mean()

    print(f"\n  E1/E2 Resistivity contrast: {rt_e1:.1f} / {rt_e2:.1f} = {rt_e1/rt_e2:.2f}x")
    print(f"  E1/E2 Vp contrast: {vp_e1:.0f} / {vp_e2:.0f} = {vp_e1/vp_e2:.3f}x")

print("\n" + "=" * 70)
print("OUTPUT FILES")
print("=" * 70)
print("""
Each .npz file contains:
  - vp:           (nz, nx) P-wave velocity (m/s)
  - vs:           (nz, nx) S-wave velocity (m/s)
  - density:      (nz, nx) Bulk density (g/cc)
  - resistivity:  (nz, nx) Resistivity (ohm-m)
  - x_coords:     (nx,) X coordinates (m)
  - z_coords:     (nz,) Z coordinates (m)
  - zone_mask:    (nz, nx) Zone classification IDs
  - Sw_gas:       Water saturation for gas zones
  - Sw_oil:       Water saturation for oil zones
  - scenario_name: Scenario identifier

Usage:
  data = np.load('scenario_economic_sw20g_sw40o.npz')
  vp = data['vp']
  resistivity = data['resistivity']
""")

print("SIMULATION COMPLETE")
print("=" * 70)


