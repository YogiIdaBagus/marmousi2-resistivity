"""
Sensitivity Comparison: VP, AI, and Resistivity Response to Hydrocarbon Saturation

This script compares how P-wave velocity (VP), Acoustic Impedance (AI), and
Resistivity respond to changes in hydrocarbon saturation from low (sub-economic)
to high (economic) levels.

Reference:
- Constable, S. (2010). Ten years of marine CSEM for hydrocarbon exploration.
  Geophysics, 75(5), 75A67-75A81.
- Batzle, M., & Wang, Z. (1992). Seismic properties of pore fluids.
  Geophysics, 57(11), 1396-1408.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import csv
from scipy.optimize import minimize
import matplotlib as mpl
mpl.rcParams['font.family'] = 'serif'
mpl.rcParams['mathtext.fontset'] = 'dejavuserif'

# Paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
OUTPUT_DIR = os.path.join(PROJECT_DIR, 'output')
TABLES_DIR = os.path.join(PROJECT_DIR, 'tables')

# =============================================================================
# CONSTANTS
# =============================================================================

# Temperature gradient
SURFACE_TEMP_C = 20.0
TEMP_GRADIENT_C_PER_M = 0.025  # 25 C/km

# Pressure gradient (normal hydrostatic)
WATER_DENSITY_G_CC = 1.01
PORE_PRESSURE_GRADIENT_MPA_PER_M = (WATER_DENSITY_G_CC * 1000 * 9.81) / 1e6

# Gas constant
R_GAS_CONSTANT = 8.314  # J/(mol K)

# Mineral properties (quartz-dominated sandstone)
K_MINERAL = 38.0  # GPa (quartz bulk modulus)
MU_MINERAL = 44.0  # GPa (quartz shear modulus)
RHO_MINERAL = 2.65  # g/cc

# Archie parameters
ARCHIE_M = 2.0  # Cementation exponent
ARCHIE_A = 1.0  # Tortuosity factor
ARCHIE_N = 2.0  # Saturation exponent

# Reference brine resistivity
RW_REF = 0.311  # ohm-m at 15°C, 35000 ppm NaCl

# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def celsius_to_kelvin(c):
    return c + 273.15

def get_temperature_at_depth(depth_m):
    """Calculate temperature at depth using gradient."""
    return SURFACE_TEMP_C + TEMP_GRADIENT_C_PER_M * depth_m

def get_pressure_at_depth(depth_m):
    """Calculate pore pressure at depth."""
    return depth_m * PORE_PRESSURE_GRADIENT_MPA_PER_M

# =============================================================================
# FLUID PROPERTY FUNCTIONS (Batzle & Wang 1992)
# =============================================================================

def calc_brine_properties(temp_c, pressure_mpa, salinity_ppm=35000):
    """Calculate Brine Density (g/cc) and Bulk Modulus (GPa)."""
    T = temp_c
    P = pressure_mpa
    S = salinity_ppm / 1e6

    # Pure water density (Eq. 27a in B&W 1992)
    rho_w = (1.0 + 1e-6 * (-80*T - 3.3*T**2 + 0.00175*T**3 + 489*P
             - 2*T*P + 0.016*T**2*P - 1.3e-5*T**3*P
             - 0.333*P**2 - 0.002*T*P**2))

    # Brine density (Eq. 27b in B&W 1992)
    rho_brine = (rho_w + S * (0.668 + 0.44*S + 1e-6 * (300*P - 2400*P*S
                + T*(80 + 3*T - 3300*S - 13*P + 47*P*S))))

    # Pure water velocity (Eq. 28 in B&W 1992)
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

    # Brine velocity (Eq. 29 in B&W 1992)
    v_brine = (v_w + S * (1170 - 9.6*T + 0.055*T**2 - 8.5e-5*T**3 + 2.6*P
               - 0.0029*T*P - 0.0476*P**2)
               + S**1.5 * (780 - 10*P + 0.16*P**2) - 1820*S**2)

    # Bulk modulus from velocity and density
    k_brine_gpa = rho_brine * (v_brine**2) / 1e6

    return rho_brine, k_brine_gpa


def calc_z_factor(T_pr, P_pr):
    """Helper function to calculate Z-factor for gas."""
    E = 0.109 * (3.85 - T_pr)**2 * np.exp(-(0.45 + 8*(0.56 - 1/T_pr)**2) * P_pr**1.2 / T_pr)
    Z = (0.03 + 0.00527 * (3.5 - T_pr)**3) * P_pr \
        + (0.642*T_pr - 0.007*T_pr**4 - 0.52) + E
    return max(Z, 0.3)


def calc_gas_properties(temp_c, pressure_mpa, specific_gravity=0.6):
    """Calculate Gas Density (g/cc) and Bulk Modulus (GPa)."""
    T = temp_c
    P = pressure_mpa
    G = specific_gravity

    # Pseudocritical properties
    T_pc = 94.72 + 170.75*G - 30.95*G**2  # Kelvin
    P_pc = 4.892 - 0.4048*G  # MPa

    # Pseudoreduced properties
    T_pr = celsius_to_kelvin(T) / T_pc
    P_pr = P / P_pc

    # Z-factor
    Z = calc_z_factor(T_pr, P_pr)
    Z = max(min(Z, 1.5), 0.3)

    # Gas density
    M_gas = 28.8 * G
    T_K = celsius_to_kelvin(T)
    rho_gas = P * M_gas / (Z * R_GAS_CONSTANT * T_K)

    # Gas adiabatic bulk modulus
    gamma_0 = (0.85 + 5.6/(P_pr + 2) + 27.1/(P_pr + 3.5)**2
               - 8.7 * np.exp(-0.65*(P_pr + 1)))

    # dZ/dP_pr for bulk modulus correction
    dP = 0.01
    Z_plus = calc_z_factor(T_pr, P_pr + dP)
    Z_minus = calc_z_factor(T_pr, P_pr - dP)
    dZ_dPpr = (Z_plus - Z_minus) / (2 * dP)

    f = P_pr / Z * dZ_dPpr
    K_gas = P * gamma_0 / (1 - f) / 1000  # GPa
    K_gas = max(K_gas, P / 1000 * 0.8)

    return rho_gas, K_gas


def calc_oil_properties(temp_c, pressure_mpa, api=30, gor_ratio=500, gas_grav=0.6):
    """Calculate Oil Density (g/cc) and Bulk Modulus (GPa)."""
    T = temp_c
    P = pressure_mpa
    G = gas_grav
    Rs = gor_ratio

    # Reference density at surface
    rho_0 = 141.5 / (api + 131.5)

    # Maximum dissolved gas
    Rs_max = 2.03 * G * (P * np.exp(4.12/G - 0.00377*T))**1.205 if P > 0 else 0
    Rs_eff = min(Rs, Rs_max) if Rs_max > 0 else Rs

    # Pseudo-density
    rho_p = rho_0 / ((1 + 0.001*Rs_eff)**0.5)

    # Formation volume factor
    T_F = T * 9/5 + 32
    B0 = 0.972 + 0.00038 * (2.4*Rs_eff * np.sqrt(G/rho_0) + T_F + 17.8)**1.175

    # Saturated oil density
    rho_s = (rho_0 + 0.0012 * G * Rs_eff) / B0

    # Pressure correction
    rho_oil = rho_s + (0.00277*P - 1.71e-7*P**3) * (rho_s - 1.15)**2 + 3.49e-4*P

    # Oil velocity
    v_p = 2096 * np.sqrt(rho_p / (2.6 - rho_p)) - 3.7*T + 4.64*P + 0.0115 * (4.12/G - 0.00377*T - 1) * T * P
    if Rs_eff > 0:
        v_oil = v_p * (1 - 0.0001 * Rs_eff)
    else:
        v_oil = v_p
    v_oil = max(v_oil, 800)

    # Bulk modulus
    k_oil_gpa = rho_oil * (v_oil**2) / 1e6

    return rho_oil, k_oil_gpa

# =============================================================================
# FLUID MIXING AND ROCK PHYSICS
# =============================================================================

def reuss_fluid_modulus(Sw, K_w, K_hc):
    """
    Reuss (isostress) average — Wood's equation.
    Appropriate for oil-water mixing (both incompressible liquids, pore-scale mixing).
    """
    if Sw <= 0:
        return K_hc
    if Sw >= 1:
        return K_w
    Shc = 1 - Sw
    return 1.0 / (Sw/K_w + Shc/K_hc)


def fluid_modulus(Sw, K_w, K_hc, fluid_type):
    """
    Dispatch fluid mixing law based on fluid type.
    Gas: percolation model (Constable 2010, gas connectivity threshold)
    Oil: Reuss/Wood's equation (both liquids, no connectivity threshold)
    """
    if fluid_type == 'GAS':
        return percolation_fluid_modulus(Sw, K_w, K_hc)
    else:
        return reuss_fluid_modulus(Sw, K_w, K_hc)


def percolation_fluid_modulus(Sw, K_w, K_hc, Sg_knee=0.06, slope=8.4093, decay=0.0614,
                               K_boost=1.14, boost_decay=0.01):
    """
    Percolation model for fluid modulus that matches Constable (2010) Figure 4.

    The model captures:
    1. At Sg=0, effective K_water is boosted by K_boost factor
    2. The boost decays quickly with gas saturation
    3. Linear transition from Voigt to Reuss for Sg < Sg_knee
    4. Exponential approach to Reuss (f=1) after Sg_knee
    """
    if Sw <= 0:
        return K_hc
    if Sw >= 1:
        return K_w * K_boost

    Sg = 1 - Sw

    # Effective boost that decays quickly with Sg
    effective_boost = 1 + (K_boost - 1) * np.exp(-Sg / boost_decay)
    K_water_eff = K_w * effective_boost

    # Voigt (upper bound - isolated bubbles, high modulus)
    K_voigt = Sw * K_water_eff + Sg * K_hc

    # Reuss (lower bound - connected gas, low modulus)
    K_reuss = 1.0 / (Sw/K_water_eff + Sg/K_hc)

    # Linear-then-exponential transition
    if Sg < Sg_knee:
        f = slope * Sg
    else:
        f_at_knee = slope * Sg_knee
        f = 1 - (1 - f_at_knee) * np.exp(-(Sg - Sg_knee) / decay)

    f = min(max(f, 0), 1.0)

    K_fl = K_voigt * (1 - f) + K_reuss * f
    return K_fl


def gassmann_k_sat(K_frame, K_mineral, K_fluid, phi):
    """Calculate saturated bulk modulus using Gassmann's equation."""
    if phi <= 0 or K_mineral <= 0:
        return K_frame
    numerator = (1 - K_frame/K_mineral)**2
    denominator = phi/K_fluid + (1-phi)/K_mineral - K_frame/K_mineral**2
    if denominator <= 0:
        return K_frame
    return K_frame + numerator / denominator


def inverse_gassmann_k_frame(K_sat, K_mineral, K_fluid, phi):
    """Back-calculate frame modulus from saturated modulus."""
    if phi <= 0 or K_mineral <= 0 or K_fluid <= 0:
        return 0.0

    a = phi/K_fluid + (1-phi)/K_mineral
    b = 1.0/K_mineral
    c = b**2

    A = 1/K_mineral**2 - c
    B = -2/K_mineral + K_sat*c + a
    C = 1 - K_sat*a

    if abs(A) < 1e-12:
        if abs(B) < 1e-12:
            return 0.0
        return -C/B

    discriminant = B**2 - 4*A*C
    if discriminant < 0:
        return 0.0

    root1 = (-B + np.sqrt(discriminant)) / (2*A)
    root2 = (-B - np.sqrt(discriminant)) / (2*A)
    valid_roots = [r for r in [root1, root2] if 0 < r < K_sat]

    if not valid_roots:
        return max(0, min(root1, root2))
    return min(valid_roots)

# =============================================================================
# RESISTIVITY MODELS
# =============================================================================

def calculate_brine_resistivity(temp_c, Rw_ref=RW_REF, T_ref=15.0):
    """Calculate brine resistivity at temperature using Arps equation."""
    return Rw_ref * (T_ref + 21.5) / (temp_c + 21.5)


def archie_resistivity(Rw, phi, Sw, m=ARCHIE_M, a=ARCHIE_A, n=ARCHIE_N):
    """Standard Archie's equation: Rt = a*Rw / (phi^m * Sw^n)"""
    if Sw <= 0:
        return np.inf
    F = a / phi**m
    return F * Rw / Sw**n


def hs_lower_bound_resistivity(Rw, phi, Sw, m=ARCHIE_M, a=ARCHIE_A):
    """Hashin-Shtrikman lower bound for gas bubbles in water."""
    if Sw <= 0:
        return np.inf
    if Sw >= 1:
        return a * Rw / phi**m
    F = a / phi**m
    sigma_w = 1.0 / Rw
    sigma_eff = sigma_w * 2.0 * Sw / (3.0 - Sw)
    return F / sigma_eff

# =============================================================================
# SENSITIVITY ANALYSIS CORE FUNCTIONS
# =============================================================================

def calculate_vp_ai_at_sw(phi, K_frame, mu_frame, K_mat, rho_mat,
                          rho_brine, K_brine, rho_hc, K_hc, Sw,
                          fluid_type='GAS'):
    """
    Calculate VP and AI at a given water saturation.

    Returns: Vp (m/s), AI (g/cc * m/s), rho_bulk (g/cc)
    """
    # Fluid mixture
    Shc = 1 - Sw
    rho_fl = Sw * rho_brine + Shc * rho_hc
    K_fl = fluid_modulus(Sw, K_brine, K_hc, fluid_type)

    # Bulk density
    rho_bulk = (1 - phi) * rho_mat + phi * rho_fl

    # Saturated bulk modulus (Gassmann)
    K_sat = gassmann_k_sat(K_frame, K_mat, K_fl, phi)

    # P-wave modulus and velocity
    M = K_sat + 4.0/3.0 * mu_frame
    if M <= 0 or rho_bulk <= 0:
        return 0, 0, rho_bulk

    Vp = np.sqrt(M / rho_bulk) * 1000  # m/s
    AI = rho_bulk * Vp  # g/cc * m/s

    return Vp, AI, rho_bulk


def calculate_resistivity_at_sw(Rw, phi, Sw, model='archie'):
    """
    Calculate resistivity at a given water saturation.

    model: 'archie' or 'hs_lower'
    Returns: Rt (ohm-m)
    """
    if model == 'hs_lower':
        return hs_lower_bound_resistivity(Rw, phi, Sw)
    else:
        return archie_resistivity(Rw, phi, Sw)


def calculate_sensitivity_metrics(values_low, values_high):
    """
    Calculate sensitivity metrics.

    Returns: absolute_change, relative_change (%), contrast_ratio
    """
    abs_change = values_high - values_low
    rel_change = (values_high - values_low) / values_low * 100 if values_low != 0 else np.inf
    contrast = values_high / values_low if values_low != 0 else np.inf
    return abs_change, rel_change, contrast

# =============================================================================
# ZONE PROPERTIES FROM CSV (from back_calculate.py output)
# =============================================================================

def load_zone_properties_from_backcalc(csv_file=None):
    if csv_file is None:
        csv_file = os.path.join(TABLES_DIR, 'zone_properties.csv')
    """
    Load zone properties from back_calculate.py output CSV.

    This uses the results of the Gassmann back-calculation with percolation mixing,
    which is more accurate than simple density-based porosity calculation.

    NOTE: For forward simulation, we use depth-dependent temperature (not the
    back-calculation temperature from the CSV, which used Martin's uniform T=200°F).
    """
    zones = []
    with open(csv_file, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            zone_id = row['ID'].strip()
            depth = float(row['Depth_m'])
            # Use depth-dependent temperature for forward simulation
            # (back_calculate.py used Martin's T=200°F for rock frame back-calculation)
            temp_c = get_temperature_at_depth(depth)
            pressure_mpa = get_pressure_at_depth(depth)
            phi = float(row['Phi'])

            # Calculate fluid properties at this depth
            rho_brine, K_brine = calc_brine_properties(temp_c, pressure_mpa)

            fluid_type = row['Type'].strip()
            if fluid_type == 'GAS':
                rho_hc, K_hc = calc_gas_properties(temp_c, pressure_mpa, 0.6)
                gor = 0
            else:
                # Get GOR from fluid_substitution_table.csv
                gor = get_gor_for_zone(zone_id)
                rho_hc, K_hc = calc_oil_properties(temp_c, pressure_mpa, 30, gor)

            zone = {
                'id': zone_id,
                'fluid': fluid_type,
                'depth': depth,
                'phi': phi,
                'K_frame': float(row['K_frame_GPa']),
                'mu_frame': float(row['Mu_frame_GPa']),
                'K_mat': float(row['K_mat_GPa']),
                'rho_mat': float(row['Rho_mat_gcc']),
                'temp_c': temp_c,
                'pressure_mpa': pressure_mpa,
                'rho_brine': rho_brine,
                'K_brine': K_brine,
                'rho_hc_fluid': rho_hc,
                'K_hc_fluid': K_hc,
                'gor': gor,
            }
            zones.append(zone)
    return zones


def get_gor_for_zone(zone_id, csv_file=None):
    if csv_file is None:
        csv_file = os.path.join(TABLES_DIR, 'fluid_substitution_table.csv')
    """Get GOR for a zone from fluid substitution table."""
    with open(csv_file, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row['ID'].strip() == zone_id:
                gor_str = row['Gas-oil ratio']
                if '/' in gor_str:
                    return float(gor_str.split('/')[1])
    return 0

# =============================================================================
# MAIN SENSITIVITY ANALYSIS
# =============================================================================

def run_sensitivity_analysis(Sw_low=0.70, Sw_high=0.30, zone_props_csv=None):
    if zone_props_csv is None:
        zone_props_csv = os.path.join(TABLES_DIR, 'zone_properties.csv')
    """
    Run sensitivity analysis comparing VP, AI, and Resistivity response
    to hydrocarbon saturation change.

    Parameters:
    -----------
    Sw_low : float
        Water saturation for low HC case (sub-economic, e.g., 70% = fizz gas)
    Sw_high : float
        Water saturation for high HC case (economic, e.g., 30% = commercial)
    zone_props_csv : str
        Path to zone_properties.csv from back_calculate.py

    Shc_low = 1 - Sw_low = 30% (sub-economic)
    Shc_high = 1 - Sw_high = 70% (economic)
    """

    Shc_low = 1 - Sw_low  # Low HC saturation (sub-economic)
    Shc_high = 1 - Sw_high  # High HC saturation (economic)

    print("=" * 100)
    print("SENSITIVITY COMPARISON: VP, AI, AND RESISTIVITY RESPONSE TO HYDROCARBON SATURATION")
    print("=" * 100)
    print(f"\nSaturation Scenarios:")
    print(f"  Low HC (sub-economic):  Sw = {Sw_low*100:.0f}% (Shc = {Shc_low*100:.0f}%)")
    print(f"  High HC (economic):     Sw = {Sw_high*100:.0f}% (Shc = {Shc_high*100:.0f}%)")
    print()

    # Load zone properties from back_calculate.py output (uses percolation mixing)
    zones = load_zone_properties_from_backcalc(zone_props_csv)

    results = []

    for zone in zones:

        # Calculate VP and AI at both saturations
        Vp_low, AI_low, rho_low = calculate_vp_ai_at_sw(
            zone['phi'], zone['K_frame'], zone['mu_frame'], zone['K_mat'], zone['rho_mat'],
            zone['rho_brine'], zone['K_brine'], zone['rho_hc_fluid'], zone['K_hc_fluid'],
            Sw_low, fluid_type=zone['fluid']
        )

        Vp_high, AI_high, rho_high = calculate_vp_ai_at_sw(
            zone['phi'], zone['K_frame'], zone['mu_frame'], zone['K_mat'], zone['rho_mat'],
            zone['rho_brine'], zone['K_brine'], zone['rho_hc_fluid'], zone['K_hc_fluid'],
            Sw_high, fluid_type=zone['fluid']
        )

        # Calculate resistivity at both saturations
        Rw = calculate_brine_resistivity(zone['temp_c'])

        Rt_low_archie = calculate_resistivity_at_sw(Rw, zone['phi'], Sw_low, 'archie')
        Rt_high_archie = calculate_resistivity_at_sw(Rw, zone['phi'], Sw_high, 'archie')

        # Wet case references
        Vp_wet, AI_wet, _ = calculate_vp_ai_at_sw(
            zone['phi'], zone['K_frame'], zone['mu_frame'], zone['K_mat'], zone['rho_mat'],
            zone['rho_brine'], zone['K_brine'], zone['rho_hc_fluid'], zone['K_hc_fluid'],
            1.0, fluid_type=zone['fluid']
        )
        Rt_wet = calculate_resistivity_at_sw(Rw, zone['phi'], 1.0, 'archie')

        # Calculate sensitivity metrics
        _, Vp_rel_change, Vp_contrast = calculate_sensitivity_metrics(Vp_low, Vp_high)
        _, AI_rel_change, AI_contrast = calculate_sensitivity_metrics(AI_low, AI_high)
        _, Rt_rel_change_archie, Rt_contrast_archie = calculate_sensitivity_metrics(Rt_low_archie, Rt_high_archie)
        # Calculate contrast from wet case (for anomaly detection)
        Vp_anomaly_low = (Vp_wet - Vp_low) / Vp_wet * 100
        Vp_anomaly_high = (Vp_wet - Vp_high) / Vp_wet * 100
        AI_anomaly_low = (AI_wet - AI_low) / AI_wet * 100
        AI_anomaly_high = (AI_wet - AI_high) / AI_wet * 100
        Rt_anomaly_low_archie = Rt_low_archie / Rt_wet
        Rt_anomaly_high_archie = Rt_high_archie / Rt_wet

        result = {
            'id': zone['id'],
            'fluid': zone['fluid'],
            'depth': zone['depth'],
            'phi': zone['phi'],
            'Rw': Rw,
            # VP
            'Vp_wet': Vp_wet,
            'Vp_low': Vp_low,
            'Vp_high': Vp_high,
            'Vp_rel_change': Vp_rel_change,
            'Vp_contrast': Vp_contrast,
            'Vp_anomaly_low': Vp_anomaly_low,
            'Vp_anomaly_high': Vp_anomaly_high,
            # AI
            'AI_wet': AI_wet,
            'AI_low': AI_low,
            'AI_high': AI_high,
            'AI_rel_change': AI_rel_change,
            'AI_contrast': AI_contrast,
            'AI_anomaly_low': AI_anomaly_low,
            'AI_anomaly_high': AI_anomaly_high,
            # Resistivity (Archie)
            'Rt_wet': Rt_wet,
            'Rt_low_archie': Rt_low_archie,
            'Rt_high_archie': Rt_high_archie,
            'Rt_rel_change_archie': Rt_rel_change_archie,
            'Rt_contrast_archie': Rt_contrast_archie,
            'Rt_anomaly_low_archie': Rt_anomaly_low_archie,
            'Rt_anomaly_high_archie': Rt_anomaly_high_archie,
        }
        results.append(result)

    return results, Sw_low, Sw_high


def print_results_table(results, Sw_low, Sw_high):
    """Print formatted results table."""

    Shc_low = (1 - Sw_low) * 100
    Shc_high = (1 - Sw_high) * 100

    print("\n" + "=" * 120)
    print(f"PROPERTY VALUES AT Shc = {Shc_low:.0f}% (LOW) vs Shc = {Shc_high:.0f}% (HIGH)")
    print("=" * 120)

    print(f"\n{'Zone':<5} {'Type':<5} {'φ(%)':<6} | "
          f"{'Vp_low':>7} {'Vp_high':>7} {'Δ(%)':>6} | "
          f"{'AI_low':>7} {'AI_high':>7} {'Δ(%)':>6} | "
          f"{'Rt_low':>7} {'Rt_high':>7} {'Δ(%)':>7}")
    print("-" * 120)

    for r in results:
        print(f"{r['id']:<5} {r['fluid']:<5} {r['phi']*100:<6.1f} | "
              f"{r['Vp_low']:>7.0f} {r['Vp_high']:>7.0f} {r['Vp_rel_change']:>+6.1f} | "
              f"{r['AI_low']/1000:>7.1f} {r['AI_high']/1000:>7.1f} {r['AI_rel_change']:>+6.1f} | "
              f"{r['Rt_low_archie']:>7.1f} {r['Rt_high_archie']:>7.1f} {r['Rt_rel_change_archie']:>+7.0f}")

    print("-" * 120)

    # Calculate averages
    avg_vp_change = np.mean([abs(r['Vp_rel_change']) for r in results])
    avg_ai_change = np.mean([abs(r['AI_rel_change']) for r in results])
    avg_rt_change = np.mean([abs(r['Rt_rel_change_archie']) for r in results])

    print(f"\n{'AVERAGE ABSOLUTE CHANGE:':<30} | "
          f"{'VP: ':>4}{avg_vp_change:>5.1f}% | "
          f"{'AI: ':>4}{avg_ai_change:>5.1f}% | "
          f"{'Rt (Archie): ':>12}{avg_rt_change:>6.0f}%")

    print(f"\n{'SENSITIVITY RATIO (Rt/VP):':<30}   {avg_rt_change/avg_vp_change:>6.1f}x")
    print(f"{'SENSITIVITY RATIO (Rt/AI):':<30}   {avg_rt_change/avg_ai_change:>6.1f}x")

    # Anomaly detection comparison
    print("\n" + "=" * 120)
    print("ANOMALY DETECTION: CONTRAST FROM WET CASE")
    print("=" * 120)
    print(f"\n{'Zone':<5} {'Type':<5} | "
          f"{'Vp anomaly @':>12} {'Vp anomaly @':>12} | "
          f"{'AI anomaly @':>12} {'AI anomaly @':>12} | "
          f"{'Rt contrast @':>13} {'Rt contrast @':>13}")
    print(f"{'':5} {'':5} | "
          f"{'Shc='+str(int(Shc_low))+'%':>12} {'Shc='+str(int(Shc_high))+'%':>12} | "
          f"{'Shc='+str(int(Shc_low))+'%':>12} {'Shc='+str(int(Shc_high))+'%':>12} | "
          f"{'Shc='+str(int(Shc_low))+'%':>13} {'Shc='+str(int(Shc_high))+'%':>13}")
    print("-" * 120)

    for r in results:
        print(f"{r['id']:<5} {r['fluid']:<5} | "
              f"{r['Vp_anomaly_low']:>11.1f}% {r['Vp_anomaly_high']:>11.1f}% | "
              f"{r['AI_anomaly_low']:>11.1f}% {r['AI_anomaly_high']:>11.1f}% | "
              f"{r['Rt_anomaly_low_archie']:>12.1f}x {r['Rt_anomaly_high_archie']:>12.1f}x")

    print("-" * 120)

    return results


def create_sensitivity_plots(results, Sw_low, Sw_high):
    """Create comprehensive sensitivity comparison plots."""

    Shc_low = (1 - Sw_low) * 100
    Shc_high = (1 - Sw_high) * 100

    fig = plt.figure(figsize=(12, 10))

    # Colors: Gas = red, Oil = green
    gas_color = '#E31A1C'  # Red for gas
    oil_color = '#33A02C'  # Green for oil
    vp_color = '#0072B2'   # Blue for VP
    ai_color = '#D55E00'   # Vermillion for AI
    rt_color = '#CC79A7'   # Pink for Rt

    zones = [r['id'] for r in results]
    x = np.arange(len(zones))
    width = 0.35

    # --- Panel 1: Relative Change Comparison (Bar Chart) ---
    ax1 = fig.add_subplot(2, 2, 1)

    Sw_range = np.linspace(0.10, 0.95, 50)

    # Use Zone A (high porosity gas) as example
    zone_example = [r for r in results if r['id'] == 'A'][0]
    zone_data = load_zone_properties_from_backcalc()[0]  # Zone A

    Vp_curve = []
    AI_curve = []
    for sw in Sw_range:
        vp, ai, _ = calculate_vp_ai_at_sw(
            zone_data['phi'], zone_data['K_frame'], zone_data['mu_frame'],
            zone_data['K_mat'], zone_data['rho_mat'],
            zone_data['rho_brine'], zone_data['K_brine'],
            zone_data['rho_hc_fluid'], zone_data['K_hc_fluid'], sw,
            fluid_type=zone_data['fluid']
        )
        Vp_curve.append(vp)
        AI_curve.append(ai)

    Shc_range = (1 - Sw_range) * 100

    ax1_vp = ax1
    ax1_ai = ax1.twinx()

    line1, = ax1_vp.plot(Shc_range, Vp_curve, color=vp_color, linewidth=2, label='VP')
    line2, = ax1_ai.plot(Shc_range, np.array(AI_curve)/1000, color=ai_color, linewidth=2, linestyle='--', label='AI')

    ax1_vp.set_xlabel('Hydrocarbon Saturation (%)', fontsize=16)
    ax1_vp.set_ylabel('VP (m/s)', fontsize=16, color=vp_color)
    ax1_ai.set_ylabel('AI (×10³ g/cc·m/s)', fontsize=16, color=ai_color)
    ax1_vp.tick_params(axis='y', labelcolor=vp_color, labelsize=14)
    ax1_ai.tick_params(axis='y', labelcolor=ai_color, labelsize=14)
    ax1_vp.tick_params(axis='x', labelsize=14)

    # Mark the low and high Shc regions with colorblind-safe colors
    axv1 = ax1_vp.axvspan(Shc_low-5, Shc_low+5, alpha=0.2, color='#F0E442', label='Low $S_{hc}$')
    axv2 = ax1_vp.axvspan(Shc_high-5, Shc_high+5, alpha=0.2, color='#009E73', label='High $S_{hc}$')

    ax1_vp.legend([line1, line2, axv1, axv2], ['$V_P$', 'AI', 'Low $S_{hc}$', 'High $S_{hc}$'], loc='upper right', fontsize=14)
    ax1_vp.grid(True, linestyle='--', alpha=0.4)
    # Place panel label outside frame at lower left
    ax1.text(-0.12, -0.12, '(a)', transform=ax1.transAxes, fontsize=14, fontweight='bold', va='top', ha='left')

    # --- Panel 2: Resistivity Response Curves ---
    ax2 = fig.add_subplot(2, 2, 2)

    Rw = calculate_brine_resistivity(zone_data['temp_c'])

    Rt_archie_curve = [calculate_resistivity_at_sw(Rw, zone_data['phi'], sw, 'archie') for sw in Sw_range]
    ax2.semilogy(Shc_range, Rt_archie_curve, color=rt_color, linewidth=2, label='Archie')

    ax2.set_xlabel('Hydrocarbon Saturation (%)', fontsize=16)
    ax2.set_ylabel('Resistivity (Ω·m)', fontsize=16)
    ax2.tick_params(axis='both', labelsize=14)

    ax2.axvspan(Shc_low-5, Shc_low+5, alpha=0.2, color='#F0E442', label='Low $S_{hc}$')
    ax2.axvspan(Shc_high-5, Shc_high+5, alpha=0.2, color='#009E73', label='High $S_{hc}$')
    ax2.legend(loc='upper left', fontsize=14)
    ax2.grid(True, linestyle='--', alpha=0.4, which='both')
    # Place panel label outside frame at lower left
    ax2.text(-0.12, -0.12, '(b)', transform=ax2.transAxes, fontsize=14, fontweight='bold', va='top', ha='left')

    # --- Panel 3: Sensitivity Ratio Comparison (use log scale) ---
    ax3 = fig.add_subplot(2, 2, 3)

    sensitivity_ratio_vp = [abs(r['Rt_rel_change_archie']) / max(abs(r['Vp_rel_change']), 0.1) for r in results]
    sensitivity_ratio_ai = [abs(r['Rt_rel_change_archie']) / max(abs(r['AI_rel_change']), 0.1) for r in results]

    bars1 = ax3.bar(x - width/2, sensitivity_ratio_vp, width, label='Rt/VP',
                    color=[gas_color if r['fluid']=='GAS' else oil_color for r in results], alpha=0.7)
    bars2 = ax3.bar(x + width/2, sensitivity_ratio_ai, width, label='Rt/AI',
                    color=[gas_color if r['fluid']=='GAS' else oil_color for r in results], alpha=0.5,
                    hatch='//')

    ax3.set_ylabel('Sensitivity Ratio (Rt/Seismic)', fontsize=16)
    ax3.set_xlabel('Zone', fontsize=16)
    ax3.set_xticks(x)
    ax3.set_xticklabels(zones)
    ax3.tick_params(axis='both', labelsize=14)
    ax3.legend(loc='upper left', fontsize=14)
    ax3.axhline(y=1, color='black', linestyle='--', alpha=0.5)
    ax3.set_yscale('log')  # Use log scale for large range
    ax3.grid(True, linestyle='--', alpha=0.4, axis='y')
    # Place panel label outside frame at lower left
    ax3.text(-0.12, -0.12, '(c)', transform=ax3.transAxes, fontsize=14, fontweight='bold', va='top', ha='left')

    # Add value labels
    for bar, val in zip(bars1, sensitivity_ratio_vp):
        ax3.annotate(f'{val:.0f}×', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                    xytext=(0, 3), textcoords='offset points', ha='center', fontsize=13)

    # --- Panel 4: Anomaly Detection Comparison ---
    ax4 = fig.add_subplot(2, 2, 4)

    # VP anomaly from wet case
    vp_anomaly_low = [r['Vp_anomaly_low'] for r in results]
    vp_anomaly_high = [r['Vp_anomaly_high'] for r in results]

    gas_idx = [i for i, r in enumerate(results) if r['fluid'] == 'GAS']
    oil_idx = [i for i, r in enumerate(results) if r['fluid'] != 'GAS']
    if gas_idx:
        ax4.scatter([vp_anomaly_low[i] for i in gas_idx], [vp_anomaly_high[i] for i in gas_idx],
                    c=gas_color, s=150, marker='o', edgecolors='black', linewidths=1.5, zorder=5)
    if oil_idx:
        ax4.scatter([vp_anomaly_low[i] for i in oil_idx], [vp_anomaly_high[i] for i in oil_idx],
                    c=oil_color, s=150, marker='s', edgecolors='black', linewidths=1.5, zorder=5)

    for i, r in enumerate(results):
        ax4.annotate(r['id'], (vp_anomaly_low[i], vp_anomaly_high[i]),
                     xytext=(10, -10), textcoords='offset points', fontsize=14)

    ax4.plot([0, 50], [0, 50], 'k--', alpha=0.5, label='1:1 line')
    ax4.set_xlabel(f'VP Anomaly at Shc={Shc_low:.0f}% (%)', fontsize=16)
    ax4.set_ylabel(f'VP Anomaly at Shc={Shc_high:.0f}% (%)', fontsize=16)
    ax4.tick_params(axis='both', labelsize=14)
    ax4.grid(True, linestyle='--', alpha=0.4)
    # Place panel label outside frame at lower left
    ax4.text(-0.12, -0.12, '(d)', transform=ax4.transAxes, fontsize=14, fontweight='bold', va='top', ha='left')
    # Add legend explaining diagonal line - lower right for 1:1 line plot
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor=gas_color, markersize=10, label='Gas'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor=oil_color, markersize=10, label='Oil'),
        Line2D([0], [0], color='k', linestyle='--', label='1:1 (no change)')
    ]
    ax4.legend(handles=legend_elements, loc='lower right', fontsize=13)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'sensitivity_comparison.png'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(OUTPUT_DIR, 'sensitivity_comparison.svg'), bbox_inches='tight')

    return fig


def create_constable_style_plot(results, Sw_low, Sw_high):
    """
    Create Constable (2010) Figure 4 style plot showing VP and Resistivity
    vs hydrocarbon saturation, with key saturation levels marked.
    """
    # Colors: Gas = red, Oil = green
    GAS_COLOR = '#E31A1C'  # Red for gas
    OIL_COLOR = '#33A02C'  # Green for oil

    Shc_low = (1 - Sw_low) * 100
    Shc_high = (1 - Sw_high) * 100

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

    # Use representative zone (Zone A - high porosity gas)
    zone_data = load_zone_properties_from_backcalc()[0]  # Zone A
    phi = zone_data['phi']

    Sw_range = np.linspace(0.05, 0.99, 100)
    Shc_range = (1 - Sw_range) * 100

    # Calculate curves
    Vp_curve = []
    for sw in Sw_range:
        vp, _, _ = calculate_vp_ai_at_sw(
            zone_data['phi'], zone_data['K_frame'], zone_data['mu_frame'],
            zone_data['K_mat'], zone_data['rho_mat'],
            zone_data['rho_brine'], zone_data['K_brine'],
            zone_data['rho_hc_fluid'], zone_data['K_hc_fluid'], sw,
            fluid_type=zone_data['fluid']
        )
        Vp_curve.append(vp)

    Rw = calculate_brine_resistivity(zone_data['temp_c'])
    Rt_archie = [calculate_resistivity_at_sw(Rw, phi, sw, 'archie') for sw in Sw_range]
    # Rt_hs = [calculate_resistivity_at_sw(Rw, phi, sw, 'hs_lower') for sw in Sw_range]

    # --- Left Panel: Constable-style VP + Resistivity ---
    ax1_vp = ax1
    ax1_rt = ax1.twinx()

    # VP curve
    line_vp, = ax1_vp.plot(Shc_range, np.array(Vp_curve)/1000, color=GAS_COLOR, linewidth=3, label='VP')
    ax1_vp.set_ylabel('P-wave Velocity (km/s)', fontsize=16, color=GAS_COLOR)
    ax1_vp.tick_params(axis='y', labelcolor=GAS_COLOR, labelsize=10)
    ax1_vp.tick_params(axis='x', labelsize=10)
    ax1_vp.set_ylim(0.5, 2.0)

    # Resistivity curves
    line_archie, = ax1_rt.semilogy(Shc_range, Rt_archie, 'k--', linewidth=2, label='Archie')
    # line_hs, = ax1_rt.semilogy(Shc_range, Rt_hs, 'k-', linewidth=2, label='HS Lower')
    ax1_rt.set_ylabel('Resistivity (Ω·m)', fontsize=16)
    ax1_rt.tick_params(axis='y', labelsize=10)
    ax1_rt.set_ylim(1, 100)

    ax1.set_xlabel('Hydrocarbon Saturation (%)', fontsize=16)
    ax1.set_xlim(0, 100)

    # Mark key saturation regions with colorblind-safe colors
    ax1_vp.axvline(x=Shc_low, color='#D55E00', linestyle=':', linewidth=2, alpha=0.8)
    ax1_vp.axvline(x=Shc_high, color='#009E73', linestyle=':', linewidth=2, alpha=0.8)

    ax1_vp.annotate(f'$S_{{hc}}$={Shc_low:.0f}%', xy=(Shc_low, 1.85),
                   fontsize=14, ha='center', color='#D55E00',
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    ax1_vp.annotate(f'$S_{{hc}}$={Shc_high:.0f}%', xy=(Shc_high, 1.85),
                   fontsize=14, ha='center', color='#009E73',
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    # Add "fizz gas" region
    ax1_vp.axvspan(5, 25, alpha=0.1, color='gray')
    ax1_vp.annotate('Fizz gas', xy=(15, 0.6), fontsize=14, style='italic')

    ax1.legend([line_vp, line_archie], ['VP', 'Rt (Archie)'],
               loc='center right', fontsize=14)
    ax1.grid(True, linestyle='--', alpha=0.4)
    # Place panel label outside frame at lower left
    ax1.text(-0.12, -0.12, '(a)', transform=ax1.transAxes, fontsize=14, fontweight='bold', va='top', ha='left')

    # --- Right Panel: Sensitivity Comparison ---
    # Calculate normalized sensitivity (% change per 1% Shc change)

    # For VP
    vp_at_low = Vp_curve[np.argmin(np.abs(Sw_range - Sw_low))]
    vp_at_high = Vp_curve[np.argmin(np.abs(Sw_range - Sw_high))]
    vp_sensitivity = abs(vp_at_high - vp_at_low) / vp_at_low * 100 / (Shc_high - Shc_low)

    # For Resistivity (Archie)
    rt_at_low = Rt_archie[np.argmin(np.abs(Sw_range - Sw_low))]
    rt_at_high = Rt_archie[np.argmin(np.abs(Sw_range - Sw_high))]
    rt_sensitivity = abs(rt_at_high - rt_at_low) / rt_at_low * 100 / (Shc_high - Shc_low)

    # Calculate average across all zones
    all_vp_sens = []
    all_ai_sens = []
    all_rt_sens = []

    for r in results:
        vp_sens = abs(r['Vp_rel_change']) / (Shc_high - Shc_low)
        ai_sens = abs(r['AI_rel_change']) / (Shc_high - Shc_low)
        rt_sens = abs(r['Rt_rel_change_archie']) / (Shc_high - Shc_low)
        all_vp_sens.append(vp_sens)
        all_ai_sens.append(ai_sens)
        all_rt_sens.append(rt_sens)

    categories = ['VP', 'AI', 'Resistivity']
    avg_sensitivities = [np.mean(all_vp_sens), np.mean(all_ai_sens), np.mean(all_rt_sens)]

    # Colorblind-safe colors
    colors = [GAS_COLOR, '#D55E00', '#CC79A7']
    bars = ax2.bar(categories, avg_sensitivities, color=colors, alpha=0.7, edgecolor='black')

    ax2.set_ylabel('Average Sensitivity\n(% change per 1% Shc change)', fontsize=16)
    ax2.tick_params(axis='both', labelsize=14)
    ax2.set_yscale('log')  # Use log scale for bar chart
    ax2.grid(True, linestyle='--', alpha=0.4, axis='y')
    # Place panel label outside frame at lower left
    ax2.text(-0.12, -0.12, '(b)', transform=ax2.transAxes, fontsize=14, fontweight='bold', va='top', ha='left')

    # Add value labels
    for bar, val in zip(bars, avg_sensitivities):
        ax2.annotate(f'{val:.2f}', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                    xytext=(0, 5), textcoords='offset points', ha='center', fontsize=14, fontweight='bold')

    # Add sensitivity ratio annotation
    rt_vp_ratio = avg_sensitivities[2] / avg_sensitivities[0]
    rt_ai_ratio = avg_sensitivities[2] / avg_sensitivities[1]

    ax2.annotate(f'Rt/VP: {rt_vp_ratio:.0f}×\nRt/AI: {rt_ai_ratio:.0f}×',
                 xy=(0.5, 0.75), xycoords='axes fraction', fontsize=14,
                 bbox=dict(boxstyle='round', facecolor='white', edgecolor='black'),
                 ha='center')

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'constable_style_sensitivity.png'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(OUTPUT_DIR, 'constable_style_sensitivity.svg'), bbox_inches='tight')
    print(f"\nFigure saved to: constable_style_sensitivity.png")

    return fig


def create_economic_detection_plot(results, Sw_low, Sw_high):
    """
    Create plot showing ability to distinguish economic vs sub-economic HC.
    """
    # Colors: Gas = red, Oil = green
    GAS_COLOR = '#E31A1C'  # Red for gas
    OIL_COLOR = '#33A02C'  # Green for oil

    Shc_low = (1 - Sw_low) * 100
    Shc_high = (1 - Sw_high) * 100

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    gas_zones = [r for r in results if r['fluid'] == 'GAS']
    oil_zones = [r for r in results if r['fluid'] == 'OIL']

    # --- Panel 1: VP Discrimination ---
    ax1 = axes[0, 0]

    for r in gas_zones:
        # Increase arrow visibility with thicker lines
        ax1.annotate('', xy=(r['Vp_high'], r['depth']), xytext=(r['Vp_low'], r['depth']),
                    arrowprops=dict(arrowstyle='->', color=GAS_COLOR, lw=2.5))
        ax1.scatter([r['Vp_low']], [r['depth']], c=GAS_COLOR, s=80, marker='o',
                   edgecolors='black', alpha=0.5)
        ax1.scatter([r['Vp_high']], [r['depth']], c=GAS_COLOR, s=120, marker='o',
                   edgecolors='black')
        # Position labels to avoid overlap
        ax1.annotate(r['id'], (r['Vp_high'], r['depth']), 
                    xytext=(-5, 7), textcoords='offset points', fontsize=14)

    for r in oil_zones:
        ax1.annotate('', xy=(r['Vp_high'], r['depth']), xytext=(r['Vp_low'], r['depth']),
                    arrowprops=dict(arrowstyle='->', color=OIL_COLOR, lw=2.5))
        ax1.scatter([r['Vp_low']], [r['depth']], c=OIL_COLOR, s=80, marker='s',
                   edgecolors='black', alpha=0.5)
        ax1.scatter([r['Vp_high']], [r['depth']], c=OIL_COLOR, s=120, marker='s',
                   edgecolors='black')
        ax1.annotate(r['id'], (r['Vp_high'], r['depth']), 
                    xytext=(0, -15), textcoords='offset points', fontsize=14)

    ax1.set_xlabel('VP (m/s)', fontsize=16)
    ax1.set_ylabel('Depth (m)', fontsize=16)
    ax1.tick_params(axis='both', labelsize=14)
    ax1.invert_yaxis()

    ax1.grid(True, linestyle='--', alpha=0.4)
    # Place panel label outside frame at lower left
    ax1.text(-0.12, -0.12, '(a)', transform=ax1.transAxes, fontsize=14, fontweight='bold', va='top', ha='left')
    # Legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor=GAS_COLOR, markersize=10, label='Gas'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor=OIL_COLOR, markersize=10, label='Oil'),
    ]
    ax1.legend(handles=legend_elements, loc='upper right', fontsize=14)

    # --- Panel 2: AI Discrimination ---
    ax2 = axes[0, 1]

    for r in gas_zones:
        ax2.annotate('', xy=(r['AI_high']/1000, r['depth']), xytext=(r['AI_low']/1000, r['depth']),
                    arrowprops=dict(arrowstyle='->', color=GAS_COLOR, lw=2.5))
        ax2.scatter([r['AI_low']/1000], [r['depth']], c=GAS_COLOR, s=80, marker='o',
                   edgecolors='black', alpha=0.5)
        ax2.scatter([r['AI_high']/1000], [r['depth']], c=GAS_COLOR, s=120, marker='o',
                   edgecolors='black')
        ax2.annotate(r['id'], (r['AI_high']/1000, r['depth']),
                    xytext=(-5, 7), textcoords='offset points', fontsize=14)

    for r in oil_zones:
        ax2.annotate('', xy=(r['AI_high']/1000, r['depth']), xytext=(r['AI_low']/1000, r['depth']),
                    arrowprops=dict(arrowstyle='->', color=OIL_COLOR, lw=2.5))
        ax2.scatter([r['AI_low']/1000], [r['depth']], c=OIL_COLOR, s=80, marker='s',
                   edgecolors='black', alpha=0.5)
        ax2.scatter([r['AI_high']/1000], [r['depth']], c=OIL_COLOR, s=120, marker='s',
                   edgecolors='black')
        ax2.annotate(r['id'], (r['AI_high']/1000, r['depth']),
                    xytext=(5, -12), textcoords='offset points', fontsize=14)

    ax2.set_xlabel('AI (×10³ g/cc·m/s)', fontsize=16)
    ax2.set_ylabel('Depth (m)', fontsize=16)
    ax2.tick_params(axis='both', labelsize=14)
    ax2.invert_yaxis()

    ax2.grid(True, linestyle='--', alpha=0.4)
    # Place panel label outside frame at lower left
    ax2.text(-0.12, -0.12, '(b)', transform=ax2.transAxes, fontsize=14, fontweight='bold', va='top', ha='left')

    # --- Panel 3: Resistivity Discrimination ---
    ax3 = axes[1, 0]

    for r in gas_zones:
        # Use arrows for resistivity too, with log-scale awareness
        ax3.annotate('', xy=(r['Rt_high_archie'], r['depth']), xytext=(r['Rt_low_archie'], r['depth']),
                    arrowprops=dict(arrowstyle='->', color=GAS_COLOR, lw=2.5))
        ax3.scatter([r['Rt_low_archie']], [r['depth']], c=GAS_COLOR, s=80, marker='o',
                   edgecolors='black', alpha=0.5)
        ax3.scatter([r['Rt_high_archie']], [r['depth']], c=GAS_COLOR, s=120, marker='o',
                   edgecolors='black')
        ax3.annotate(r['id'], (r['Rt_low_archie'], r['depth']),
                     xytext=(-15, -15), textcoords='offset points', fontsize=14)

    for r in oil_zones:
        ax3.annotate('', xy=(r['Rt_high_archie'], r['depth']), xytext=(r['Rt_low_archie'], r['depth']),
                    arrowprops=dict(arrowstyle='->', color=OIL_COLOR, lw=2.5))
        ax3.scatter([r['Rt_low_archie']], [r['depth']], c=OIL_COLOR, s=80, marker='s',
                   edgecolors='black', alpha=0.5)
        ax3.scatter([r['Rt_high_archie']], [r['depth']], c=OIL_COLOR, s=120, marker='s',
                   edgecolors='black')
        ax3.annotate(r['id'], (r['Rt_low_archie'], r['depth']),
                     xytext=(5, -15), textcoords='offset points', fontsize=14)

    ax3.set_xlabel('Resistivity (Ω·m)', fontsize=16)
    ax3.set_ylabel('Depth (m)', fontsize=16)
    ax3.tick_params(axis='both', labelsize=14)
    ax3.set_xscale('log')
    ax3.invert_yaxis()

    ax3.grid(True, linestyle='--', alpha=0.4, which='both')
    # Place panel label outside frame at lower left
    ax3.text(-0.12, -0.12, '(c)', transform=ax3.transAxes, fontsize=14, fontweight='bold', va='top', ha='left')

    # --- Panel 4: Summary Statistics ---
    ax4 = axes[1, 1]

    # Calculate discrimination metrics
    metrics = {
        'VP': {'low': [], 'high': [], 'sep': []},
        'AI': {'low': [], 'high': [], 'sep': []},
        'Rt': {'low': [], 'high': [], 'sep': []}
    }

    for r in results:
        # Relative separation (high - low) / low
        metrics['VP']['sep'].append(abs(r['Vp_high'] - r['Vp_low']) / r['Vp_low'] * 100)
        metrics['AI']['sep'].append(abs(r['AI_high'] - r['AI_low']) / r['AI_low'] * 100)
        metrics['Rt']['sep'].append(abs(r['Rt_high_archie'] - r['Rt_low_archie']) / r['Rt_low_archie'] * 100)

    categories = ['VP', 'AI', 'Resistivity']
    separations = [np.mean(metrics['VP']['sep']),
                   np.mean(metrics['AI']['sep']),
                   np.mean(metrics['Rt']['sep'])]

    # Colorblind-safe colors
    colors = [GAS_COLOR, '#D55E00', '#CC79A7']
    bars = ax4.bar(categories, separations, color=colors, alpha=0.7, edgecolor='black')

    ax4.set_ylabel('Mean Relative Separation (%)', fontsize=16)

    ax4.tick_params(axis='both', labelsize=14)
    ax4.set_yscale('log')
    ax4.grid(True, linestyle='--', alpha=0.4, axis='y')
    # Place panel label outside frame at lower left
    ax4.text(-0.12, -0.12, '(d)', transform=ax4.transAxes, fontsize=14, fontweight='bold', va='top', ha='left')

    # Add value labels - position outside bar for clarity
    for bar, val in zip(bars, separations):
        ax4.annotate(f'{val:.0f}%', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()*1.1),
                    ha='center', fontsize=14, fontweight='bold')

    # Add ratio annotation - cleaner formatting
    ax4.annotate(f'Rt/VP: {separations[2]/separations[0]:.0f}×\nRt/AI: {separations[2]/separations[1]:.0f}×',
                 xy=(0.5, 0.6), xycoords='axes fraction', fontsize=14,
                 bbox=dict(boxstyle='round', facecolor='white', edgecolor='black'),
                 ha='center')

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'economic_detection_comparison.png'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(OUTPUT_DIR, 'economic_detection_comparison.svg'), bbox_inches='tight')
    print(f"\nFigure saved to: economic_detection_comparison.png")

    return fig


def print_conclusion(results, Sw_low, Sw_high):
    """Print summary."""

    Shc_low = (1 - Sw_low) * 100
    Shc_high = (1 - Sw_high) * 100

    # Calculate average sensitivities
    avg_vp_change = np.mean([abs(r['Vp_rel_change']) for r in results])
    avg_ai_change = np.mean([abs(r['AI_rel_change']) for r in results])
    avg_rt_change = np.mean([abs(r['Rt_rel_change_archie']) for r in results])

    print("\n" + "=" * 100)
    print("SENSITIVITY COMPARISON")
    print("=" * 100)

    print(f"""
For hydrocarbon saturation change from {Shc_low:.0f}% (sub-economic) to {Shc_high:.0f}% (economic):

  Average Property Changes (across all Marmousi2 zones):
  -------------------------------------------------------
  VP:          {avg_vp_change:>6.1f}%  change
  AI:          {avg_ai_change:>6.1f}%  change
  Resistivity: {avg_rt_change:>6.0f}%  change (Archie model)

  Sensitivity Ratios:
  -------------------
  Resistivity is {avg_rt_change/avg_vp_change:.0f}× more sensitive than VP
  Resistivity is {avg_rt_change/avg_ai_change:.0f}× more sensitive than AI
""")
    print("=" * 100)


# =============================================================================
# MAIN
# =============================================================================

# Define saturation scenarios
# Low HC: Sw = 70% (Shc = 30%) - sub-economic "fizz gas"
# High HC: Sw = 30% (Shc = 70%) - economic accumulation
Sw_low = 0.70   # 30% HC saturation (sub-economic)
Sw_high = 0.30  # 70% HC saturation (economic)

# Run analysis
results, Sw_low, Sw_high = run_sensitivity_analysis(Sw_low, Sw_high)

# Print results table
print_results_table(results, Sw_low, Sw_high)

# Create plots
fig1 = create_sensitivity_plots(results, Sw_low, Sw_high)
fig2 = create_constable_style_plot(results, Sw_low, Sw_high)
fig3 = create_economic_detection_plot(results, Sw_low, Sw_high)

# Print conclusion
print_conclusion(results, Sw_low, Sw_high)

# plt.show()
