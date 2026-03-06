import os
import csv
import math
import numpy as np
from scipy.optimize import minimize_scalar, minimize
import matplotlib as mpl
mpl.rcParams['font.family'] = 'serif'
mpl.rcParams['mathtext.fontset'] = 'dejavuserif'
import matplotlib.pyplot as plt

# Paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
OUTPUT_DIR = os.path.join(PROJECT_DIR, 'output')
TABLES_DIR = os.path.join(PROJECT_DIR, 'tables')

# =============================================================================
# CONSTANTS
# =============================================================================

# Martin (2006) used uniform temperature T = 200°F = 93.3°C for fluid substitution
# We use this for back-calculation to get rock frame properties consistent with Martin
# Forward simulations (sensitivity, resistivity) will use depth-dependent T
MARTIN_TEMP_C = 93.3  # 200°F as used by Martin (2006)
USE_MARTIN_TEMP_FOR_BACKCALC = True  # Set False to use depth-dependent T

# Temperature gradient (for reference, not used in back-calculation)
SURFACE_TEMP_C = 20.0  # Surface temperature
TEMP_GRADIENT_C_PER_M = 0.025  # 25 C/km

# Pressure Gradient: Normal hydrostatic based on water density 1.01 g/cc
WATER_DENSITY_G_CC = 1.01
PORE_PRESSURE_GRADIENT_MPA_PER_M = (WATER_DENSITY_G_CC * 1000 * 9.81) / 1e6

# Standard Constants
R_GAS_CONSTANT = 8.314  # J/(mol K)
STD_PRES_MPA = 0.101325
STD_TEMP_K = 288.15  # 15 C

# Mineral properties (quartz-dominated sandstone)
K_MINERAL = 38.0  # GPa (quartz bulk modulus)
MU_MINERAL = 44.0  # GPa (quartz shear modulus)
RHO_MINERAL = 2.65  # g/cc

def celsius_to_kelvin(c):
    return c + 273.15

def fahrenheit_to_celsius(f):
    return (f - 32) * 5.0 / 9.0

def psi_to_mpa(psi):
    return psi * 0.00689476

def mpa_to_psi(mpa):
    return mpa / 0.00689476

def gcc_to_kgm3(rho):
    return rho * 1000.0

def get_temperature_at_depth(depth_m):
    """Calculate temperature at depth using gradient."""
    return SURFACE_TEMP_C + TEMP_GRADIENT_C_PER_M * depth_m

# =============================================================================
# BATZLE & WANG (1992) - Improved Implementation
# Reference: Batzle, M., & Wang, Z. (1992). Seismic properties of pore fluids.
#            Geophysics, 57(11), 1396-1408.
# =============================================================================

def calc_brine_properties(temp_c, pressure_mpa, salinity_ppm=35000):
    """
    Calculate Brine Density (g/cc) and Bulk Modulus (GPa).

    Uses Batzle & Wang (1992) equations with proper coefficients.
    Valid for: T = 0-350°C, P = 0-100 MPa, S = 0-300,000 ppm
    """
    T = temp_c
    P = pressure_mpa
    S = salinity_ppm / 1e6  # Convert to weight fraction

    # Pure water density (Eq. 27a in B&W 1992)
    rho_w = (1.0 + 1e-6 * (-80*T - 3.3*T**2 + 0.00175*T**3 + 489*P
             - 2*T*P + 0.016*T**2*P - 1.3e-5*T**3*P
             - 0.333*P**2 - 0.002*T*P**2))

    # Brine density (Eq. 27b in B&W 1992)
    rho_brine = (rho_w + S * (0.668 + 0.44*S + 1e-6 * (300*P - 2400*P*S
                + T*(80 + 3*T - 3300*S - 13*P + 47*P*S))))

    # Pure water velocity (Eq. 28 in B&W 1992) - Wilson's equation
    # Coefficients from Table 1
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
    k_brine_gpa = rho_brine * (v_brine**2) / 1e6  # GPa

    return rho_brine, k_brine_gpa

def calc_gas_properties(temp_c, pressure_mpa, specific_gravity=0.6):
    """
    Calculate Gas Density (g/cc) and Bulk Modulus (GPa).

    Uses Batzle & Wang (1992) with improved Z-factor correlation.
    Valid for natural gas with G = 0.56-1.8
    """
    T = temp_c
    P = pressure_mpa
    G = specific_gravity

    # Pseudocritical properties (Thomas et al., 1970 - Eq. 10 in B&W)
    T_pc = 94.72 + 170.75*G - 30.95*G**2  # Kelvin
    P_pc = 4.892 - 0.4048*G  # MPa

    # Pseudoreduced properties
    T_pr = celsius_to_kelvin(T) / T_pc
    P_pr = P / P_pc

    # Z-factor using Batzle & Wang (1992) Eq. 11
    # More accurate than the simple approximation
    E = 0.109 * (3.85 - T_pr)**2 * np.exp(-(0.45 + 8*(0.56 - 1/T_pr)**2) * P_pr**1.2 / T_pr)

    Z = (0.03 + 0.00527 * (3.5 - T_pr)**3) * P_pr \
        + (0.642*T_pr - 0.007*T_pr**4 - 0.52) + E

    # Ensure Z is physically reasonable
    Z = max(Z, 0.3)
    Z = min(Z, 1.5)

    # Gas density (Eq. 12 in B&W)
    # rho = PM / (ZRT) where P in MPa, M in g/mol, R in J/(mol·K), T in K
    # rho (kg/m³) = P(Pa) * M(kg/mol) / (Z * R * T) = P(MPa)*1e6 * M(g/mol)*1e-3 / (Z * R * T)
    # rho (g/cc) = rho(kg/m³) / 1000 = P(MPa) * M(g/mol) / (Z * R * T)
    M_gas = 28.8 * G  # Molecular weight in g/mol
    T_K = celsius_to_kelvin(T)
    rho_gas = P * M_gas / (Z * R_GAS_CONSTANT * T_K)  # g/cc

    # Gas adiabatic bulk modulus (Eq. 13-15 in B&W)
    # gamma_0 = 0.85 + 5.6/(P_pr + 2) + 27.1/(P_pr + 3.5)^2 - 8.7*exp(-0.65*(P_pr + 1))
    gamma_0 = (0.85 + 5.6/(P_pr + 2) + 27.1/(P_pr + 3.5)**2
               - 8.7 * np.exp(-0.65*(P_pr + 1)))

    # dZ/dP_pr for bulk modulus correction
    # Approximate derivative
    dP = 0.01
    Z_plus = calc_z_factor(T_pr, P_pr + dP)
    Z_minus = calc_z_factor(T_pr, P_pr - dP)
    dZ_dPpr = (Z_plus - Z_minus) / (2 * dP)

    # Bulk modulus
    f = P_pr / Z * dZ_dPpr
    K_gas = P * gamma_0 / (1 - f) / 1000  # GPa

    # Ensure K_gas is positive and reasonable
    K_gas = max(K_gas, P / 1000 * 0.8)  # At minimum, ideal gas behavior

    return rho_gas, K_gas


def calc_z_factor(T_pr, P_pr):
    """Helper function to calculate Z-factor for derivative."""
    E = 0.109 * (3.85 - T_pr)**2 * np.exp(-(0.45 + 8*(0.56 - 1/T_pr)**2) * P_pr**1.2 / T_pr)
    Z = (0.03 + 0.00527 * (3.5 - T_pr)**3) * P_pr \
        + (0.642*T_pr - 0.007*T_pr**4 - 0.52) + E
    return max(Z, 0.3)

def calc_oil_properties(temp_c, pressure_mpa, api, gor_ratio, gas_grav=0.6):
    """
    Calculate Oil Density (g/cc) and Bulk Modulus (GPa).

    Uses Batzle & Wang (1992) equations for live oil.
    GOR in scf/bbl (standard cubic feet per stock tank barrel).

    Parameters:
    -----------
    temp_c : float
        Temperature in Celsius
    pressure_mpa : float
        Pressure in MPa
    api : float
        API gravity of stock tank oil
    gor_ratio : float
        Gas-oil ratio in scf/bbl
    gas_grav : float
        Gas specific gravity (default 0.6)
    """
    T = temp_c
    P = pressure_mpa
    G = gas_grav
    Rs = gor_ratio

    # Reference density at surface (15.6°C, 1 atm)
    rho_0 = 141.5 / (api + 131.5)  # g/cc

    # Maximum dissolved gas (bubble point) - Eq. 19 in B&W
    # Rs_max = 2.03 * G * (P * exp(4.12/G - 0.00377*T))^1.205
    # If Rs > Rs_max, use Rs_max (undersaturated oil)
    Rs_max = 2.03 * G * (P * np.exp(4.12/G - 0.00377*T))**1.205 if P > 0 else 0
    Rs_eff = min(Rs, Rs_max) if Rs_max > 0 else Rs

    # Pseudo-density accounting for dissolved gas (Eq. 20 in B&W)
    rho_p = rho_0 / ((1 + 0.001*Rs_eff)**0.5)

    # Formation volume factor B0 (Eq. 18 in B&W) - field units
    T_F = T * 9/5 + 32  # Convert to Fahrenheit
    B0 = 0.972 + 0.00038 * (2.4*Rs_eff * np.sqrt(G/rho_0) + T_F + 17.8)**1.175

    # Saturated oil density (Eq. 21 in B&W)
    rho_s = (rho_0 + 0.0012 * G * Rs_eff) / B0

    # Pressure correction for undersaturated oil (Eq. 22 in B&W)
    # Coefficient is for pressure in MPa
    rho_oil = rho_s + (0.00277*P - 1.71e-7*P**3) * (rho_s - 1.15)**2 + 3.49e-4*P

    # Oil velocity (Eq. 23-26 in B&W)
    # Dead oil velocity
    v_p = 2096 * np.sqrt(rho_p / (2.6 - rho_p)) - 3.7*T + 4.64*P + 0.0115 * (4.12/G - 0.00377*T - 1) * T * P

    # Velocity correction for dissolved gas
    # Higher GOR reduces velocity
    if Rs_eff > 0:
        v_oil = v_p * (1 - 0.0001 * Rs_eff)
    else:
        v_oil = v_p

    # Ensure velocity is positive and reasonable
    v_oil = max(v_oil, 800)  # Minimum reasonable oil velocity

    # Bulk modulus from density and velocity
    k_oil_gpa = rho_oil * (v_oil**2) / 1e6  # GPa

    return rho_oil, k_oil_gpa

# =============================================================================
# FLUID MIXING LAWS
# =============================================================================

def reuss_fluid_modulus(Sw, K_w, K_g):
    """
    Reuss (isostress) average - Wood's equation.
    Uniform gas saturation - gas and water mixed at pore scale.
    Gives sharp velocity drop at low gas saturation.
    """
    if Sw <= 0:
        return K_g
    if Sw >= 1:
        return K_w
    Sg = 1 - Sw
    return 1.0 / (Sw/K_w + Sg/K_g)


def voigt_fluid_modulus(Sw, K_w, K_g):
    """
    Voigt (isostrain) average - linear mixing.
    Patch saturation extreme - separate water and gas patches.
    Gives gradual velocity drop.
    """
    if Sw <= 0:
        return K_g
    if Sw >= 1:
        return K_w
    Sg = 1 - Sw
    return Sw * K_w + Sg * K_g


def hill_fluid_modulus(Sw, K_w, K_g):
    """
    Hill average - geometric mean of Reuss and Voigt.
    Intermediate behavior between the two bounds.
    """
    if Sw <= 0:
        return K_g
    if Sw >= 1:
        return K_w
    K_reuss = reuss_fluid_modulus(Sw, K_w, K_g)
    K_voigt = voigt_fluid_modulus(Sw, K_w, K_g)
    return np.sqrt(K_reuss * K_voigt)


def percolation_fluid_modulus(Sw, K_w, K_g, Sg_knee=0.06, slope=8.4093, decay=0.0614,
                               K_boost=1.14, boost_decay=0.01):
    """
    Linear-then-exponential model for fluid modulus that matches Constable (2010) Figure 4.

    The model captures the observed behavior:
    1. At Sg=0, effective K_water is boosted by K_boost factor
    2. The boost decays quickly with gas saturation
    3. Linear transition from Voigt to Reuss for Sg < Sg_knee
    4. Exponential approach to Reuss (f=1) after Sg_knee
    """
    if Sw <= 0:
        return K_g
    if Sw >= 1:
        return K_w * K_boost

    Sg = 1 - Sw

    # Effective boost that decays quickly with Sg
    effective_boost = 1 + (K_boost - 1) * np.exp(-Sg / boost_decay)
    K_water_eff = K_w * effective_boost

    # Voigt (upper bound - isolated bubbles, high modulus)
    K_voigt = Sw * K_water_eff + Sg * K_g

    # Reuss (lower bound - connected gas, low modulus)
    K_reuss = 1.0 / (Sw/K_water_eff + Sg/K_g)

    # Linear-then-exponential transition
    if Sg < Sg_knee:
        f = slope * Sg
    else:
        f_at_knee = slope * Sg_knee
        f = 1 - (1 - f_at_knee) * np.exp(-(Sg - Sg_knee) / decay)

    f = min(max(f, 0), 1.0)

    K_fl = K_voigt * (1 - f) + K_reuss * f
    return K_fl


def wood_relation(sw, k_brine, k_hc):
    """Legacy function - uses Reuss average (Wood's equation)."""
    if k_brine <= 0 or k_hc <= 0:
        return 0
    return reuss_fluid_modulus(sw, k_brine, k_hc)


# =============================================================================
# POROSITY AND FRAME MODULUS BACK-CALCULATION
# =============================================================================

def solve_porosity_density(rho_wet, rho_hc, rho_brine, rho_hc_fluid, sw_hc):
    """
    Simple density-based porosity calculation (legacy method).

    rho_wet = (1-phi)*rho_mat + phi*rho_brine
    rho_hc  = (1-phi)*rho_mat + phi*rho_mix
    rho_mix = Sw*rho_brine + (1-Sw)*rho_hc_fluid

    phi = (rho_wet - rho_hc) / ((1-Sw) * (rho_brine - rho_hc_fluid))
    """
    numerator = rho_wet - rho_hc
    denominator = (1 - sw_hc) * (rho_brine - rho_hc_fluid)
    if abs(denominator) < 1e-9:
        return 0.0
    return numerator / denominator


def gassmann_k_sat(K_frame, K_mineral, K_fluid, phi):
    """
    Calculate saturated bulk modulus using Gassmann's equation.

    K_sat = K_frame + (1 - K_frame/K_mineral)^2 / (phi/K_fluid + (1-phi)/K_mineral - K_frame/K_mineral^2)
    """
    if phi <= 0 or K_mineral <= 0:
        return K_frame

    numerator = (1 - K_frame/K_mineral)**2
    denominator = phi/K_fluid + (1-phi)/K_mineral - K_frame/K_mineral**2

    if denominator <= 0:
        return K_frame

    return K_frame + numerator / denominator


def inverse_gassmann_k_frame(K_sat, K_mineral, K_fluid, phi):
    """
    Back-calculate frame modulus from saturated modulus using inverse Gassmann.

    Solves: K_sat = K_frame + (1 - K_frame/K_mineral)^2 / (phi/K_fluid + (1-phi)/K_mineral - K_frame/K_mineral^2)
    """
    if phi <= 0 or K_mineral <= 0 or K_fluid <= 0:
        return 0.0

    # Gassmann coefficients
    a = phi/K_fluid + (1-phi)/K_mineral
    b = 1.0/K_mineral
    c = b**2

    # Quadratic solution for K_frame
    # (1 - K_frame/K_mineral)^2 = (K_sat - K_frame) * (a - c*K_frame)
    # Expanding: 1 - 2*K_frame/K_m + K_frame^2/K_m^2 = K_sat*a - K_sat*c*K_frame - a*K_frame + c*K_frame^2
    # Rearranging: (1/K_m^2 - c)*K_frame^2 + (-2/K_m + K_sat*c + a)*K_frame + (1 - K_sat*a) = 0

    A = 1/K_mineral**2 - c
    B = -2/K_mineral + K_sat*c + a
    C = 1 - K_sat*a

    if abs(A) < 1e-12:
        # Linear case
        if abs(B) < 1e-12:
            return 0.0
        return -C/B

    discriminant = B**2 - 4*A*C
    if discriminant < 0:
        return 0.0

    # Take the smaller positive root (K_frame < K_sat)
    root1 = (-B + np.sqrt(discriminant)) / (2*A)
    root2 = (-B - np.sqrt(discriminant)) / (2*A)

    # K_frame should be positive and less than K_sat
    valid_roots = [r for r in [root1, root2] if 0 < r < K_sat]

    if not valid_roots:
        return max(0, min(root1, root2))

    return min(valid_roots)


def joint_back_calculation(rho_wet, vp_wet, vs_wet, rho_hc, vp_hc, vs_hc,
                    rho_brine, k_brine, rho_hc_fluid, k_hc_fluid,
                    sw_hc=0.3, fluid_type='GAS', mixing='hill',
                    phi_anchor=None, k_mat_anchor=None, perturbation=0.05):
    """
    Joint back-calculation of porosity and frame modulus using both density and velocity.

    This method uses optimization to find (phi, K_mat) that best fit both:
    1. Wet case: rho_wet, Vp_wet, Vs_wet
    2. HC case: rho_hc, Vp_hc, Vs_hc

    When phi_anchor and k_mat_anchor are provided, the search is constrained to
    a narrow band (±perturbation fraction) around the anchor values. This is used
    for fine-tuning after a multi-fluid group back-calculation.

    Parameters:
    -----------
    rho_wet, vp_wet, vs_wet : float
        Water-saturated rock properties
    rho_hc, vp_hc, vs_hc : float
        Hydrocarbon-charged rock properties
    rho_brine, k_brine : float
        Brine density (g/cc) and bulk modulus (GPa)
    rho_hc_fluid, k_hc_fluid : float
        HC fluid density (g/cc) and bulk modulus (GPa)
    sw_hc : float
        Water saturation in HC zone (default 0.3)
    fluid_type : str
        'GAS' or 'OIL' - affects mixing law choice
    mixing : str
        Fluid mixing law: 'reuss', 'voigt', 'hill', 'percolation'

    Returns:
    --------
    phi : float
        Porosity (fraction)
    K_frame : float
        Frame bulk modulus (GPa)
    mu_frame : float
        Frame shear modulus (GPa)
    K_mat : float
        Matrix bulk modulus (GPa)
    misfit : float
        RMS misfit of the back-calculation
    """
    # Calculate observables from input data
    K_sat_wet = rho_wet * (vp_wet**2 - 4/3 * vs_wet**2) / 1e6  # GPa
    mu_wet = rho_wet * vs_wet**2 / 1e6  # GPa

    K_sat_hc = rho_hc * (vp_hc**2 - 4/3 * vs_hc**2) / 1e6  # GPa
    mu_hc = rho_hc * vs_hc**2 / 1e6  # GPa

    # Shear modulus should be same for dry frame (Gassmann assumption)
    # Average the two estimates
    mu_frame = (mu_wet + mu_hc) / 2

    # Fluid mixture properties for HC case
    rho_fl_mix = sw_hc * rho_brine + (1 - sw_hc) * rho_hc_fluid

    # Select mixing law based on fluid type and user choice
    if mixing == 'percolation' and fluid_type == 'GAS':
        K_fl_mix = percolation_fluid_modulus(sw_hc, k_brine, k_hc_fluid)
    elif mixing == 'hill':
        K_fl_mix = hill_fluid_modulus(sw_hc, k_brine, k_hc_fluid)
    elif mixing == 'voigt':
        K_fl_mix = voigt_fluid_modulus(sw_hc, k_brine, k_hc_fluid)
    else:  # reuss (Wood's equation)
        K_fl_mix = reuss_fluid_modulus(sw_hc, k_brine, k_hc_fluid)

    def objective(params):
        """Objective function to minimize."""
        phi, K_mat = params

        # Bounds: tight around anchor if fine-tuning, wide otherwise
        if phi_anchor is not None:
            phi_lo = phi_anchor * (1 - perturbation)
            phi_hi = phi_anchor * (1 + perturbation)
            K_mat_lo = k_mat_anchor * (1 - perturbation)
            K_mat_hi = k_mat_anchor * (1 + perturbation)
        else:
            phi_lo, phi_hi = 0.05, 0.55
            K_mat_lo, K_mat_hi = 5.0, 80.0

        if phi < phi_lo or phi > phi_hi or K_mat < K_mat_lo or K_mat > K_mat_hi:
            return 1e6

        # Calculate matrix density from wet case
        rho_mat = (rho_wet - phi * rho_brine) / (1 - phi)
        if rho_mat < 2.2 or rho_mat > 2.9:
            return 1e6

        # Back-calculate K_frame from wet case
        K_frame_wet = inverse_gassmann_k_frame(K_sat_wet, K_mat, k_brine, phi)

        # Back-calculate K_frame from HC case
        K_frame_hc = inverse_gassmann_k_frame(K_sat_hc, K_mat, K_fl_mix, phi)

        if K_frame_wet <= 0 or K_frame_hc <= 0:
            return 1e6

        # K_frame should be less than K_sat
        if K_frame_wet > K_sat_wet or K_frame_hc > K_sat_hc:
            return 1e6

        # Misfit: K_frame should be same for both cases
        K_frame_diff = (K_frame_wet - K_frame_hc)**2

        # Forward model check: predict HC density
        rho_hc_pred = (1 - phi) * rho_mat + phi * rho_fl_mix
        rho_diff = (rho_hc_pred - rho_hc)**2 * 100  # Weight density misfit

        # Forward model check: predict HC Vp
        K_frame_avg = (K_frame_wet + K_frame_hc) / 2
        K_sat_hc_pred = gassmann_k_sat(K_frame_avg, K_mat, K_fl_mix, phi)

        if K_sat_hc_pred + 4/3 * mu_frame <= 0 or rho_hc_pred <= 0:
            return 1e6

        vp_hc_pred = np.sqrt((K_sat_hc_pred + 4/3 * mu_frame) / rho_hc_pred) * 1000
        vp_diff = ((vp_hc_pred - vp_hc) / vp_hc)**2 * 100

        return K_frame_diff + rho_diff + vp_diff

    # Search grid: tight around anchor if fine-tuning, wide otherwise
    if phi_anchor is not None:
        phi_lo = phi_anchor * (1 - perturbation)
        phi_hi = phi_anchor * (1 + perturbation)
        K_mat_lo = k_mat_anchor * (1 - perturbation)
        K_mat_hi = k_mat_anchor * (1 + perturbation)
        phi_inits = np.linspace(phi_lo, phi_hi, 5)
        K_mat_inits = np.linspace(K_mat_lo, K_mat_hi, 5)
    else:
        phi_inits = np.linspace(0.10, 0.50, 9)
        K_mat_inits = [20, 30, 38, 45, 55]

    best_result = None
    best_misfit = 1e9

    for phi_init in phi_inits:
        for K_mat_init in K_mat_inits:
            try:
                result = minimize(objective, [phi_init, K_mat_init],
                                  method='Nelder-Mead',
                                  options={'xatol': 1e-6, 'fatol': 1e-8, 'maxiter': 500})
                if result.fun < best_misfit:
                    best_misfit = result.fun
                    best_result = result
            except Exception:
                continue

    if best_result is None or best_misfit > 1e5:
        if phi_anchor is not None:
            # Fine-tune failed: fall back to multi-fluid anchor
            K_frame_wet = inverse_gassmann_k_frame(K_sat_wet, k_mat_anchor, k_brine, phi_anchor)
            return phi_anchor, K_frame_wet, mu_frame, k_mat_anchor, 1e6
        # Fall back to density-based estimate with quartz matrix
        phi_est = max(0.10, min(0.50, (rho_wet - rho_hc) / ((1-sw_hc) * (rho_brine - rho_hc_fluid)) if abs(rho_brine - rho_hc_fluid) > 0.01 else 0.25))
        return phi_est, inverse_gassmann_k_frame(K_sat_wet, K_MINERAL, k_brine, phi_est), mu_frame, K_MINERAL, 1e6

    phi_opt, K_mat_opt = best_result.x
    if phi_anchor is not None:
        phi_opt = max(phi_anchor * (1 - perturbation), min(phi_anchor * (1 + perturbation), phi_opt))
        K_mat_opt = max(k_mat_anchor * (1 - perturbation), min(k_mat_anchor * (1 + perturbation), K_mat_opt))
    else:
        phi_opt = max(0.05, min(0.54, phi_opt))
        K_mat_opt = max(5.0, min(79.0, K_mat_opt))

    # Final K_frame calculation
    K_frame_wet = inverse_gassmann_k_frame(K_sat_wet, K_mat_opt, k_brine, phi_opt)
    K_frame_hc = inverse_gassmann_k_frame(K_sat_hc, K_mat_opt, K_fl_mix, phi_opt)
    K_frame_opt = max(0, (K_frame_wet + K_frame_hc) / 2)

    return phi_opt, K_frame_opt, mu_frame, K_mat_opt, best_misfit


def multi_fluid_back_calculation(rho_wet, vp_wet, vs_wet,
                                 hc_cases, rho_brine, k_brine, sw_hc=0.3):
    """
    Multi-fluid back-calculation of porosity and frame modulus using water-wet plus
    multiple HC-charged cases (e.g. gas AND oil from same rock).

    Finds single (phi, K_mat) that best fits all cases simultaneously.

    Parameters:
    -----------
    rho_wet, vp_wet, vs_wet : float
        Water-saturated rock properties (shared across all cases)
    hc_cases : list of dict
        Each dict: {'rho_hc': float, 'vp_hc': float, 'vs_hc': float,
                     'rho_hc_fluid': float, 'k_hc_fluid': float,
                     'fluid_type': 'GAS'|'OIL'}
    rho_brine, k_brine : float
        Brine density (g/cc) and bulk modulus (GPa)
    sw_hc : float
        Water saturation in HC zone (default 0.3)

    Returns:
    --------
    phi, K_frame, mu_frame, K_mat, misfit
    """
    # Observables from water-wet case
    K_sat_wet = rho_wet * (vp_wet**2 - 4/3 * vs_wet**2) / 1e6
    mu_wet = rho_wet * vs_wet**2 / 1e6

    # Pre-compute HC observables and fluid mixtures for each case
    cases = []
    mu_estimates = [mu_wet]
    for hc in hc_cases:
        K_sat_hc = hc['rho_hc'] * (hc['vp_hc']**2 - 4/3 * hc['vs_hc']**2) / 1e6
        mu_hc = hc['rho_hc'] * hc['vs_hc']**2 / 1e6
        mu_estimates.append(mu_hc)

        rho_fl_mix = sw_hc * rho_brine + (1 - sw_hc) * hc['rho_hc_fluid']

        # Mixing law: percolation for gas, Reuss for oil
        if hc['fluid_type'] == 'GAS':
            K_fl_mix = percolation_fluid_modulus(sw_hc, k_brine, hc['k_hc_fluid'])
        else:
            K_fl_mix = reuss_fluid_modulus(sw_hc, k_brine, hc['k_hc_fluid'])

        cases.append({
            'K_sat_hc': K_sat_hc,
            'rho_hc': hc['rho_hc'],
            'vp_hc': hc['vp_hc'],
            'rho_fl_mix': rho_fl_mix,
            'K_fl_mix': K_fl_mix,
        })

    mu_frame = np.mean(mu_estimates)

    def objective(params):
        phi, K_mat = params

        if phi <= 0.05 or phi >= 0.55 or K_mat <= 5.0 or K_mat >= 80.0:
            return 1e6

        rho_mat = (rho_wet - phi * rho_brine) / (1 - phi)
        if rho_mat < 2.2 or rho_mat > 2.9:
            return 1e6

        # K_frame from wet case
        K_frame_wet = inverse_gassmann_k_frame(K_sat_wet, K_mat, k_brine, phi)
        if K_frame_wet <= 0 or K_frame_wet > K_sat_wet:
            return 1e6

        total_misfit = 0.0
        K_frame_all = [K_frame_wet]

        for c in cases:
            K_frame_hc = inverse_gassmann_k_frame(c['K_sat_hc'], K_mat, c['K_fl_mix'], phi)
            if K_frame_hc <= 0 or K_frame_hc > c['K_sat_hc']:
                return 1e6
            K_frame_all.append(K_frame_hc)

            # K_frame consistency with wet case
            total_misfit += (K_frame_wet - K_frame_hc)**2

            # Density prediction
            rho_hc_pred = (1 - phi) * rho_mat + phi * c['rho_fl_mix']
            total_misfit += (rho_hc_pred - c['rho_hc'])**2 * 100

            # Vp prediction
            K_frame_avg = (K_frame_wet + K_frame_hc) / 2
            K_sat_pred = gassmann_k_sat(K_frame_avg, K_mat, c['K_fl_mix'], phi)
            if K_sat_pred + 4/3 * mu_frame <= 0 or rho_hc_pred <= 0:
                return 1e6
            vp_pred = np.sqrt((K_sat_pred + 4/3 * mu_frame) / rho_hc_pred) * 1000
            total_misfit += ((vp_pred - c['vp_hc']) / c['vp_hc'])**2 * 100

        return total_misfit

    # Multi-start optimization
    best_result = None
    best_misfit = 1e9

    for phi_init in np.linspace(0.10, 0.50, 9):
        for K_mat_init in [20, 30, 38, 45, 55]:
            try:
                result = minimize(objective, [phi_init, K_mat_init],
                                  method='Nelder-Mead',
                                  options={'xatol': 1e-4, 'fatol': 1e-6, 'maxiter': 500})
                if result.fun < best_misfit:
                    best_misfit = result.fun
                    best_result = result
            except Exception:
                continue

    if best_result is None or best_misfit > 1e5:
        phi_est = 0.25
        return phi_est, inverse_gassmann_k_frame(K_sat_wet, K_MINERAL, k_brine, phi_est), mu_frame, K_MINERAL, 1e6

    phi_opt, K_mat_opt = best_result.x
    phi_opt = max(0.05, min(0.54, phi_opt))
    K_mat_opt = max(5.0, min(79.0, K_mat_opt))

    # Final K_frame: average across all cases
    K_frame_wet = inverse_gassmann_k_frame(K_sat_wet, K_mat_opt, k_brine, phi_opt)
    K_frame_all = [K_frame_wet]
    for c in cases:
        K_frame_all.append(inverse_gassmann_k_frame(c['K_sat_hc'], K_mat_opt, c['K_fl_mix'], phi_opt))
    K_frame_opt = max(0, np.mean(K_frame_all))

    return phi_opt, K_frame_opt, mu_frame, K_mat_opt, best_misfit


def constrained_back_calculation(rho_wet, vp_wet, vs_wet, rho_hc, vp_hc, vs_hc,
                          rho_brine, k_brine, rho_hc_fluid, k_hc_fluid,
                          sw_hc=0.3, fluid_type='GAS', mixing='percolation',
                          rho_mat_bounds=(2.55, 2.65), k_mat_bounds=(8, 40)):
    """
    Constrained back-calculation for standalone zones.

    Optimizes (rho_mat, K_mat) within physical bounds. For each rho_mat,
    phi is derived from the density equation, then K_mat is optimized
    to minimize HC Vp prediction error.

    Returns: (phi, K_frame, mu_frame, K_mat_opt, rho_mat_opt, misfit, vp_hc_pred)
    """
    # Shear modulus (fluid-independent by Gassmann)
    mu_wet = rho_wet * vs_wet**2 / 1e6
    mu_hc = rho_hc * vs_hc**2 / 1e6
    mu_frame = (mu_wet + mu_hc) / 2

    # K_sat from wet case
    K_sat_wet = rho_wet * (vp_wet**2 - 4/3 * vs_wet**2) / 1e6

    # Fluid mixture for HC case
    rho_fl_mix = sw_hc * rho_brine + (1 - sw_hc) * rho_hc_fluid
    if fluid_type == 'GAS':
        K_fl_mix = percolation_fluid_modulus(sw_hc, k_brine, k_hc_fluid)
    else:
        K_fl_mix = reuss_fluid_modulus(sw_hc, k_brine, k_hc_fluid)

    def objective(params):
        rho_mat, K_mat = params
        phi = (rho_mat - rho_wet) / (rho_mat - rho_brine)
        if phi <= 0.05 or phi >= 0.55:
            return 1e6

        K_frame_wet = inverse_gassmann_k_frame(K_sat_wet, K_mat, k_brine, phi)
        if K_frame_wet <= 0 or K_frame_wet > K_sat_wet:
            return 1e6

        K_sat_hc_pred = gassmann_k_sat(K_frame_wet, K_mat, K_fl_mix, phi)
        rho_hc_pred = (1 - phi) * rho_mat + phi * rho_fl_mix

        M_hc = K_sat_hc_pred + 4/3 * mu_frame
        if M_hc <= 0 or rho_hc_pred <= 0:
            return 1e6

        vp_hc_pred = np.sqrt(M_hc / rho_hc_pred) * 1000
        return ((vp_hc_pred - vp_hc) / vp_hc)**2

    from scipy.optimize import differential_evolution
    bounds = [rho_mat_bounds, k_mat_bounds]
    result = differential_evolution(objective, bounds, seed=42, maxiter=500,
                                    tol=1e-12, polish=True)

    rho_mat_opt, K_mat_opt = result.x
    misfit = result.fun

    # Final values
    phi = (rho_mat_opt - rho_wet) / (rho_mat_opt - rho_brine)
    K_frame = inverse_gassmann_k_frame(K_sat_wet, K_mat_opt, k_brine, phi)
    K_sat_hc_pred = gassmann_k_sat(K_frame, K_mat_opt, K_fl_mix, phi)
    rho_hc_pred = (1 - phi) * rho_mat_opt + phi * rho_fl_mix
    vp_hc_pred = np.sqrt((K_sat_hc_pred + 4/3 * mu_frame) / rho_hc_pred) * 1000

    return phi, K_frame, mu_frame, K_mat_opt, rho_mat_opt, misfit, vp_hc_pred


def shared_kmat_back_calculation(zone_data_list, sw_hc=0.3,
                          rho_mat_bounds=(2.55, 2.65), k_mat_bounds=(8, 40)):
    """
    Joint constrained back-calculation for zones sharing mineralogy but with
    different wet properties (different depths/horizons in same formation).

    Optimizes shared (rho_mat, K_mat) across all zones. Per-zone phi is
    derived from the density equation, per-zone K_frame from inverse Gassmann.

    Parameters:
    -----------
    zone_data_list : list of dict
        Each dict: {'id': str, 'rho_wet': float, 'vp_wet': float, 'vs_wet': float,
                     'rho_hc': float, 'vp_hc': float, 'vs_hc': float,
                     'rho_brine': float, 'k_brine': float,
                     'rho_hc_fluid': float, 'k_hc_fluid': float,
                     'fluid_type': 'GAS'|'OIL'}
    sw_hc : float
        Water saturation in HC zone (default 0.3)

    Returns:
    --------
    rho_mat_opt : float
        Shared matrix density (g/cc)
    K_mat_opt : float
        Shared mineral bulk modulus (GPa)
    per_zone : list of dict
        Per-zone results: phi, K_frame, mu_frame, misfit, vp_hc_pred
    total_misfit : float
    """
    # Pre-compute per-zone observables
    zones = []
    for zd in zone_data_list:
        K_sat_wet = zd['rho_wet'] * (zd['vp_wet']**2 - 4/3 * zd['vs_wet']**2) / 1e6
        mu_wet = zd['rho_wet'] * zd['vs_wet']**2 / 1e6
        K_sat_hc = zd['rho_hc'] * (zd['vp_hc']**2 - 4/3 * zd['vs_hc']**2) / 1e6
        mu_hc = zd['rho_hc'] * zd['vs_hc']**2 / 1e6
        mu_frame = (mu_wet + mu_hc) / 2

        rho_fl_mix = sw_hc * zd['rho_brine'] + (1 - sw_hc) * zd['rho_hc_fluid']
        if zd['fluid_type'] == 'GAS':
            K_fl_mix = percolation_fluid_modulus(sw_hc, zd['k_brine'], zd['k_hc_fluid'])
        else:
            K_fl_mix = reuss_fluid_modulus(sw_hc, zd['k_brine'], zd['k_hc_fluid'])

        zones.append({
            'id': zd['id'],
            'rho_wet': zd['rho_wet'], 'vp_wet': zd['vp_wet'],
            'rho_hc': zd['rho_hc'], 'vp_hc': zd['vp_hc'],
            'rho_brine': zd['rho_brine'], 'k_brine': zd['k_brine'],
            'K_sat_wet': K_sat_wet, 'K_sat_hc': K_sat_hc,
            'mu_frame': mu_frame,
            'rho_fl_mix': rho_fl_mix, 'K_fl_mix': K_fl_mix,
        })

    def objective(params):
        rho_mat, K_mat = params
        total = 0.0
        for z in zones:
            phi = (rho_mat - z['rho_wet']) / (rho_mat - z['rho_brine'])
            if phi <= 0.05 or phi >= 0.55:
                return 1e6

            K_frame = inverse_gassmann_k_frame(z['K_sat_wet'], K_mat, z['k_brine'], phi)
            if K_frame <= 0 or K_frame > z['K_sat_wet']:
                return 1e6

            K_sat_hc_pred = gassmann_k_sat(K_frame, K_mat, z['K_fl_mix'], phi)
            rho_hc_pred = (1 - phi) * rho_mat + phi * z['rho_fl_mix']
            M_hc = K_sat_hc_pred + 4/3 * z['mu_frame']
            if M_hc <= 0 or rho_hc_pred <= 0:
                return 1e6

            vp_hc_pred = np.sqrt(M_hc / rho_hc_pred) * 1000
            total += ((vp_hc_pred - z['vp_hc']) / z['vp_hc'])**2

        return total

    from scipy.optimize import differential_evolution
    bounds = [rho_mat_bounds, k_mat_bounds]
    result = differential_evolution(objective, bounds, seed=42, maxiter=500,
                                    tol=1e-12, polish=True)

    rho_mat_opt, K_mat_opt = result.x
    total_misfit = result.fun

    # Compute per-zone results
    per_zone = []
    for z in zones:
        phi = (rho_mat_opt - z['rho_wet']) / (rho_mat_opt - z['rho_brine'])
        K_frame = inverse_gassmann_k_frame(z['K_sat_wet'], K_mat_opt, z['k_brine'], phi)

        K_sat_hc_pred = gassmann_k_sat(K_frame, K_mat_opt, z['K_fl_mix'], phi)
        rho_hc_pred = (1 - phi) * rho_mat_opt + phi * z['rho_fl_mix']
        vp_hc_pred = np.sqrt((K_sat_hc_pred + 4/3 * z['mu_frame']) / rho_hc_pred) * 1000

        per_zone.append({
            'id': z['id'],
            'phi': phi,
            'K_frame': K_frame,
            'mu_frame': z['mu_frame'],
            'vp_hc_pred': vp_hc_pred,
        })

    return rho_mat_opt, K_mat_opt, per_zone, total_misfit


# Legacy function name for compatibility
def solve_porosity(rho_wet, rho_hc, rho_brine, rho_hc_fluid, sw_hc):
    """Wrapper for density-based porosity calculation."""
    return solve_porosity_density(rho_wet, rho_hc, rho_brine, rho_hc_fluid, sw_hc)


def write_detailed_report(pd, output_file):
    """Write detailed rock physics report matching the zone_properties.txt format."""
    n = len(pd['id'])
    with open(output_file, 'w') as f:
        f.write("=" * 100 + "\n")
        f.write("DETAILED ROCK PHYSICS PROPERTIES FOR MARMOUSI2 HYDROCARBON ZONES\n")
        f.write("=" * 100 + "\n\n")
        f.write("Reference: Martin (2006) Marmousi2 Model\n")
        f.write(f"Back-calculation Temperature: {MARTIN_TEMP_C:.1f} C (200 F)\n")
        f.write("Water Saturation (Sw): 30%\n")
        f.write("API Gravity: 30\n")
        f.write("Gas Specific Gravity: 0.6\n")
        f.write("Salinity: 35000 ppm\n\n")
        f.write("Formation Grouping:\n")
        f.write("  - C4/D1/D2: Same rock, fault-separated. multi_fluid_back_calculation → fine-tune ±5%\n")
        f.write("  - E1/E2: Same continuous anticline. multi_fluid_back_calculation → fine-tune ±5%\n")
        f.write("  - C1/C2/C3: Shared mineralogy. shared_kmat_back_calculation → fine-tune ±15%\n")
        f.write("  - A, B: Standalone. constrained_back_calculation (rho_mat 2.55-2.58)\n\n")

        for i in range(n):
            zone_id = pd['id'][i]
            fluid = pd['type'][i]
            depth = pd['depth'][i]
            pp = pd['pressure_mpa'][i]
            phi = pd['phi_joint'][i]
            rho_mat = pd['rho_mat'][i]
            k_frame = pd['k_frame'][i]
            mu = pd['mu_frame'][i]
            k_mat = pd['k_mat'][i]
            rho_b = pd['rho_brine'][i]
            k_b = pd['k_brine'][i]
            rho_hf = pd['rho_hc_fluid'][i]
            k_hf = pd['k_hc_fluid'][i]
            rho_fm = pd['rho_fl_mix'][i]
            k_fm = pd['k_fl_mix'][i]
            rho_wet = pd['rho_wet'][i]
            vp_wet = pd['vp_wet'][i]
            vs_wet = pd['vs_wet'][i]
            rho_hc = pd['rho_orig'][i]
            vp_hc = pd['vp_orig'][i]
            vs_hc = pd['vs_hc'][i]
            vp_pred = pd['vp_pred'][i]
            gor = pd['gor'][i]

            # Compute saturated moduli
            K_sat_wet = rho_wet * (vp_wet**2 - 4/3 * vs_wet**2) / 1e6
            K_sat_hc = rho_hc * (vp_hc**2 - 4/3 * vs_hc**2) / 1e6
            M_wet = K_sat_wet + 4/3 * mu
            M_hc = K_sat_hc + 4/3 * mu
            lam_wet = K_sat_wet - 2/3 * mu
            lam_hc = K_sat_hc - 2/3 * mu
            E_wet = mu * (3 * M_wet - 4 * mu) / (M_wet - mu) if (M_wet - mu) != 0 else 0
            E_hc = mu * (3 * M_hc - 4 * mu) / (M_hc - mu) if (M_hc - mu) != 0 else 0

            # Velocities (recompute Vs from mu_frame for consistency)
            vs_wet_calc = np.sqrt(mu / rho_wet) * 1000 if rho_wet > 0 else 0
            vs_hc_calc = np.sqrt(mu / rho_hc) * 1000 if rho_hc > 0 else 0

            # Poisson ratio
            nu_wet = (vp_wet**2 - 2*vs_wet**2) / (2*(vp_wet**2 - vs_wet**2)) if vp_wet != vs_wet else 0
            nu_hc = (vp_hc**2 - 2*vs_hc**2) / (2*(vp_hc**2 - vs_hc**2)) if vp_hc != vs_hc else 0

            # Impedances
            ai_wet = rho_wet * vp_wet
            ai_hc = rho_hc * vp_hc
            si_wet = rho_wet * vs_wet
            si_hc = rho_hc * vs_hc

            # K_frame from wet and HC (for optimization error)
            K_frame_wet = inverse_gassmann_k_frame(K_sat_wet, k_mat, k_b, phi)
            K_frame_hc = inverse_gassmann_k_frame(K_sat_hc, k_mat, k_fm, phi)
            opt_error = abs(K_frame_wet - K_frame_hc)

            f.write("-" * 100 + "\n")
            f.write(f"ZONE {zone_id} ({fluid})\n")
            f.write("-" * 100 + "\n\n")

            f.write("BASIC PARAMETERS\n")
            f.write(f"  Depth:                    {depth:.0f} m\n")
            f.write(f"  Pore Pressure:            {pp:.2f} MPa\n")
            f.write(f"  Fluid Type:               {fluid}\n")
            if fluid == 'OIL' and gor > 0:
                f.write(f"  GOR (max):                {gor:.0f} scf/bbl\n")
            f.write("\n")

            f.write("POROSITY AND MATRIX\n")
            f.write(f"  Porosity (phi):           {phi*100:.2f} %\n")
            f.write(f"  Matrix Density (rho_m):   {rho_mat:.3f} g/cc\n")
            if zone_id in ('D1', 'D2'):
                f.write("  Note: Fault-separated from C4, shares K_mat\n")
            if zone_id == 'E2':
                f.write("  Note: Same continuous anticline as E1, shares K_mat\n")
            f.write("\n")

            f.write("FLUID PROPERTIES\n")
            f.write(f"  Brine density (rho_b):    {rho_b:.4f} g/cc\n")
            f.write(f"  Brine modulus (K_b):      {k_b:.4f} GPa\n")
            f.write(f"  HC density (rho_hc):      {rho_hf:.4f} g/cc\n")
            f.write(f"  HC modulus (K_hc):        {k_hf:.4f} GPa\n")
            f.write(f"  Mix density (Sw=30%):     {rho_fm:.4f} g/cc\n")
            f.write(f"  Mix modulus (Sw=30%):     {k_fm:.4f} GPa\n")
            f.write("\n")

            f.write("FRAME AND MINERAL MODULI\n")
            f.write(f"  Mineral modulus (K_m):    {k_mat:.2f} GPa\n")
            f.write(f"  Frame modulus (K_fr):     {k_frame:.3f} GPa\n")
            f.write(f"  Shear modulus (mu):       {mu:.3f} GPa\n")
            f.write(f"  K_fr/K_m ratio:           {k_frame/k_mat:.4f}\n")
            f.write(f"  K_frame consistency:      {opt_error:.4f} GPa\n")
            f.write("\n")

            f.write("SATURATED MODULI\n")
            f.write(f"  {'':28s} {'Water-wet':>12s} {'HC-charged':>12s}\n")
            f.write(f"  K_sat (GPa):              {K_sat_wet:>12.3f} {K_sat_hc:>12.3f}\n")
            f.write(f"  Mu (GPa):                 {mu:>12.3f} {mu:>12.3f}\n")
            f.write(f"  M modulus (GPa):          {M_wet:>12.3f} {M_hc:>12.3f}\n")
            f.write(f"  Lambda (GPa):             {lam_wet:>12.3f} {lam_hc:>12.3f}\n")
            f.write(f"  Young modulus E (GPa):    {E_wet:>12.3f} {E_hc:>12.3f}\n")
            f.write("\n")

            f.write("VELOCITIES\n")
            f.write(f"  {'':28s} {'Water-wet':>12s} {'HC-charged':>12s}\n")
            f.write(f"  Vp (m/s):                 {vp_wet:>12.0f} {vp_hc:>12.0f}\n")
            f.write(f"  Vs (m/s):                 {vs_wet:>12.0f} {vs_hc:>12.0f}\n")
            f.write(f"  Vp/Vs:                    {vp_wet/vs_wet:>12.3f} {vp_hc/vs_hc:>12.3f}\n")
            f.write(f"  Vp predicted (m/s):       {'':>12s} {vp_pred:>12.1f}\n")
            f.write("\n")

            f.write("DENSITY\n")
            f.write(f"  {'':28s} {'Water-wet':>12s} {'HC-charged':>12s}\n")
            f.write(f"  Bulk density (g/cc):      {rho_wet:>12.3f} {rho_hc:>12.3f}\n")
            f.write("\n")

            f.write("ELASTIC RATIOS\n")
            f.write(f"  {'':28s} {'Water-wet':>12s} {'HC-charged':>12s}\n")
            f.write(f"  Poisson ratio (nu):       {nu_wet:>12.4f} {nu_hc:>12.4f}\n")
            lm_wet = lam_wet / mu if mu > 0 else 0
            lm_hc = lam_hc / mu if mu > 0 else 0
            f.write(f"  Lambda/Mu:                {lm_wet:>12.3f} {lm_hc:>12.3f}\n")
            f.write("\n")

            f.write("IMPEDANCES\n")
            f.write(f"  {'':28s} {'Water-wet':>12s} {'HC-charged':>12s}\n")
            f.write(f"  Acoustic Imp (g/cc*m/s):  {ai_wet:>12.0f} {ai_hc:>12.0f}\n")
            f.write(f"  Shear Imp (g/cc*m/s):     {si_wet:>12.0f} {si_hc:>12.0f}\n")
            f.write("\n")

        f.write("=" * 100 + "\n")
        f.write("END OF REPORT\n")
        f.write("=" * 100 + "\n")

    print(f"Detailed report saved to {output_file}")




# =============================================================================
# MAIN
# =============================================================================


file_path = os.path.join(TABLES_DIR, 'fluid_substitution_table.csv')

# Data containers for plotting and reporting
plot_data = {
    'depth': [],
    'type': [],
    'phi': [],
    'phi_joint': [],  # Back-calculation porosity
    'k_frame': [],
    'k_mat': [],
    'mu_frame': [],
    'rho_mat': [],  # Matrix density (from back-calculation or density eq.)
    'vp_orig': [],
    'vp_new': [],
    'vp_pred': [],  # Forward model prediction at original Sw
    'rho_orig': [],
    'rho_new': [],
    'misfit': [],
    'id': [],
    'temp_c': [],
    'pressure_mpa': [],
    # Additional fields for detailed report
    'rho_brine': [],
    'k_brine': [],
    'rho_hc_fluid': [],
    'k_hc_fluid': [],
    'rho_fl_mix': [],
    'k_fl_mix': [],
    'vp_wet': [],
    'vs_wet': [],
    'rho_wet': [],
    'vs_hc': [],
    'gor': [],
}

with open(file_path, 'r') as f:
    reader = csv.DictReader(f)
    rows = list(reader)

# -------------------------------------------------------------------------
# Multi-fluid back-calculation for zones sharing the same rock frame
# -------------------------------------------------------------------------
# Groups: zones with identical water-wet properties = same dry rock
#   C4 (gas) + D1 (oil) + D2 (oil): same depth, same wet Vp/Vs/rho
#   E1 (gas) + E2 (oil): same continuous anticline, same wet Vp/Vs/rho
# We back-calculate ONE (phi, K_frame, K_mat) using ALL HC cases as constraints
multi_fluid_results = {}  # key: zone_id, value: (phi, K_frame, mu_frame, K_mat, misfit)

# Define zone groups: {representative_id: [member_ids]}
zone_groups = {
    'C4_D1_D2': ['C4', 'D1', 'D2'],
    'E1_E2': ['E1', 'E2'],
}

rows_by_id = {row['ID'].strip(): row for row in rows}

for group_name, member_ids in zone_groups.items():
    # All members share water-wet properties — use the first one
    ref_row = rows_by_id[member_ids[0]]
    rho_wet = float(ref_row['Water-wet sand rho (g/cc)'])
    vp_wet = float(ref_row['Water-wet sand Vp (m/s)'])
    vs_wet = float(ref_row['Water-wet sand Vs (m/s)'])

    # Use reference depth for T/P (all at same or very similar depth)
    depth_m = float(ref_row['Depth (m)'])
    if USE_MARTIN_TEMP_FOR_BACKCALC:
        temp_c = MARTIN_TEMP_C
    else:
        temp_c = get_temperature_at_depth(depth_m)
    pore_pressure_mpa = depth_m * PORE_PRESSURE_GRADIENT_MPA_PER_M
    rho_brine, k_brine = calc_brine_properties(temp_c, pore_pressure_mpa)

    # Build HC cases from all members
    hc_cases = []
    for mid in member_ids:
        r = rows_by_id[mid]
        ft = r['Fluid'].strip()
        d = float(r['Depth (m)'])
        if USE_MARTIN_TEMP_FOR_BACKCALC:
            tc = MARTIN_TEMP_C
        else:
            tc = get_temperature_at_depth(d)
        pp = d * PORE_PRESSURE_GRADIENT_MPA_PER_M

        if ft == 'GAS':
            rho_hc_fl, k_hc_fl = calc_gas_properties(tc, pp, 0.6)
        else:
            gor_str = r['Gas-oil ratio']
            gor = float(gor_str.split('/')[1]) if '/' in gor_str else 0
            rho_hc_fl, k_hc_fl = calc_oil_properties(tc, pp, 30, gor)

        hc_cases.append({
            'rho_hc': float(r['Hydrocarbon-charged sand rho (g/cc)']),
            'vp_hc': float(r['Hydrocarbon-charged sand Vp (m/s)']),
            'vs_hc': float(r['Hydrocarbon-charged sand Vs (m/s)']),
            'rho_hc_fluid': rho_hc_fl,
            'k_hc_fluid': k_hc_fl,
            'fluid_type': ft,
        })

    # Run multi-fluid back-calculation
    phi, k_frame, mu_frame, k_mat, misfit = multi_fluid_back_calculation(
        rho_wet, vp_wet, vs_wet, hc_cases, rho_brine, k_brine, sw_hc=0.3
    )

    print(f"Multi-fluid back-calculation [{group_name}]: phi={phi*100:.1f}%, "
        f"K_fr={k_frame:.2f}, K_mat={k_mat:.1f}, misfit={misfit:.4f}")

    # Store results for all members
    for mid in member_ids:
        multi_fluid_results[mid] = (phi, k_frame, mu_frame, k_mat, misfit)

# -------------------------------------------------------------------------
# Shared-K_mat back-calculation for zones in same formation but different horizons
# -------------------------------------------------------------------------
# C1, C2, C3: gas sands in same structure, different depths (1150-1300m)
# Share mineralogy (K_mat, rho_mat) but have different wet properties
# These get wider fine-tuning bounds (±15%) since each horizon is distinct
shared_kmat_groups = {
    'C1_C2_C3': ['C1', 'C2', 'C3'],
}
shared_kmat_zone_ids = set()
for ids in shared_kmat_groups.values():
    shared_kmat_zone_ids.update(ids)

for group_name, member_ids in shared_kmat_groups.items():
    zone_data_list = []
    for mid in member_ids:
        r = rows_by_id[mid]
        ft = r['Fluid'].strip()
        d = float(r['Depth (m)'])
        if USE_MARTIN_TEMP_FOR_BACKCALC:
            tc = MARTIN_TEMP_C
        else:
            tc = get_temperature_at_depth(d)
        pp = d * PORE_PRESSURE_GRADIENT_MPA_PER_M
        rb, kb = calc_brine_properties(tc, pp)

        if ft == 'GAS':
            rho_hc_fl, k_hc_fl = calc_gas_properties(tc, pp, 0.6)
        else:
            gor_str = r['Gas-oil ratio']
            gor = float(gor_str.split('/')[1]) if '/' in gor_str else 0
            rho_hc_fl, k_hc_fl = calc_oil_properties(tc, pp, 30, gor)

        zone_data_list.append({
            'id': mid,
            'rho_wet': float(r['Water-wet sand rho (g/cc)']),
            'vp_wet': float(r['Water-wet sand Vp (m/s)']),
            'vs_wet': float(r['Water-wet sand Vs (m/s)']),
            'rho_hc': float(r['Hydrocarbon-charged sand rho (g/cc)']),
            'vp_hc': float(r['Hydrocarbon-charged sand Vp (m/s)']),
            'vs_hc': float(r['Hydrocarbon-charged sand Vs (m/s)']),
            'rho_brine': rb, 'k_brine': kb,
            'rho_hc_fluid': rho_hc_fl, 'k_hc_fluid': k_hc_fl,
            'fluid_type': ft,
        })

    rho_mat_opt, K_mat_opt, per_zone, total_misfit = shared_kmat_back_calculation(
        zone_data_list, sw_hc=0.3,
        rho_mat_bounds=(2.55, 2.60), k_mat_bounds=(8, 40))

    print(f"Shared-K_mat back-calculation [{group_name}]: K_mat={K_mat_opt:.1f}, "
        f"rho_mat={rho_mat_opt:.3f}, misfit={total_misfit:.6f}")
    for pz in per_zone:
        print(f"  {pz['id']}: phi={pz['phi']*100:.1f}%, K_fr={pz['K_frame']:.2f}")

    # Store results keyed by zone ID
    for pz in per_zone:
        multi_fluid_results[pz['id']] = (
            pz['phi'], pz['K_frame'], pz['mu_frame'], K_mat_opt, total_misfit)

print()

print("=" * 100)
print("IMPROVED ROCK PHYSICS BACK-CALCULATION")
if USE_MARTIN_TEMP_FOR_BACKCALC:
    print(f"Using: Joint density-velocity back-calculation, Percolation mixing, Martin T={MARTIN_TEMP_C:.1f}°C (200°F)")
else:
    print("Using: Joint density-velocity back-calculation, Percolation mixing, Depth-dependent T")
print("=" * 100)
print(f"{'ID':<4} {'Type':<4} {'Depth':>5} {'T(C)':>5} {'P(MPa)':>6} | "
    f"{'Phi_d':>5} {'Phi_j':>5} | {'K_fr':>5} {'K_mat':>5} {'Misfit':>6} | "
    f"{'Vp_obs':>5} {'Vp_pred':>6} {'Vp_new':>6} | {'Rho_obs':>6} {'Rho_new':>6}")
print("-" * 100)

for row in rows:
    row_id = row['ID'].strip()
    depth_m = float(row['Depth (m)'])
    fluid_type = row['Fluid'].strip()
    gor_str = row['Gas-oil ratio']

    # Parse GOR - use maximum GOR (second value)
    gor = 0.0
    if fluid_type == 'OIL' and '/' in gor_str:
        gor = float(gor_str.split('/')[1])

    # Temperature: Use Martin's uniform 200°F for back-calculation
    # This ensures rock frame properties are consistent with Martin (2006)
    if USE_MARTIN_TEMP_FOR_BACKCALC:
        temp_c = MARTIN_TEMP_C
    else:
        temp_c = get_temperature_at_depth(depth_m)
    pore_pressure_mpa = depth_m * PORE_PRESSURE_GRADIENT_MPA_PER_M

    # Fluid Properties with proper T/P
    rho_brine, k_brine = calc_brine_properties(temp_c, pore_pressure_mpa)

    if fluid_type == 'GAS':
        rho_hc_fluid, k_hc_fluid = calc_gas_properties(temp_c, pore_pressure_mpa, 0.6)
        mixing_law = 'percolation'  # Percolation for gas (Constable 2010, gas connectivity)
    else:
        rho_hc_fluid, k_hc_fluid = calc_oil_properties(temp_c, pore_pressure_mpa, 30, gor)
        mixing_law = 'reuss'  # Reuss (Wood's equation) for oil-water (both incompressible)

    # Read rock properties
    rho_wet = float(row['Water-wet sand rho (g/cc)'])
    vp_wet = float(row['Water-wet sand Vp (m/s)'])
    vs_wet = float(row['Water-wet sand Vs (m/s)'])

    rho_hc_bulk = float(row['Hydrocarbon-charged sand rho (g/cc)'])
    vp_hc_orig = float(row['Hydrocarbon-charged sand Vp (m/s)'])
    vs_hc_orig = float(row['Hydrocarbon-charged sand Vs (m/s)'])

    sw_hc_orig = 0.3  # Original Model Assumption

    # Simple density-based porosity (for comparison)
    phi_density = solve_porosity_density(rho_wet, rho_hc_bulk, rho_brine, rho_hc_fluid, sw_hc_orig)

    # Use multi-fluid result as anchor, then fine-tune per zone
    if row_id in multi_fluid_results:
        phi_mf, k_frame_mf, mu_frame_mf, k_mat_mf, _ = multi_fluid_results[row_id]
        rho_mat_mf = (rho_wet - phi_mf * rho_brine) / (1 - phi_mf)

        # -----------------------------------------------------------------
        # Fine-tuning: adjust per-zone properties around group anchor
        #
        # Same-rock groups (C4/D1/D2, E1/E2): ±5% on phi/K_frame only
        #   K_mat locked — same rock block, identical mineralogy
        #
        # Shared-mineralogy groups (C1/C2/C3): ±15% on phi/K_frame/K_mat
        #   K_mat also perturbs — different horizons may have slight
        #   variations in cementation/clay content while sharing the
        #   same dominant mineralogy
        # -----------------------------------------------------------------
        mu_fixed = mu_frame_mf
        rho_mat_fixed = rho_mat_mf

        # Fluid mixture for HC case
        rho_fl_mix = sw_hc_orig * rho_brine + (1 - sw_hc_orig) * rho_hc_fluid
        if fluid_type == 'GAS':
            k_fl_mix = percolation_fluid_modulus(sw_hc_orig, k_brine, k_hc_fluid)
        else:
            k_fl_mix = reuss_fluid_modulus(sw_hc_orig, k_brine, k_hc_fluid)

        from scipy.optimize import differential_evolution

        if row_id in shared_kmat_zone_ids:
            # 4-parameter fine-tuning: rho_mat, K_mat, phi, K_frame
            # Different horizons can have slight variations in mineralogy
            # rho_mat perturbs so phi (derived from density) can adjust freely
            pct = 0.15

            def finetune_obj_shared(params):
                p_rhomat, p_kmat, p_phi, p_kfr = params

                if p_phi <= 0.01 or p_phi >= 0.60 or p_kfr <= 0 or p_kmat <= 1:
                    return 1e6
                if p_rhomat < 2.50 or p_rhomat > 2.65:
                    return 1e6

                # --- Wet case ---
                rho_wet_pred = (1 - p_phi) * p_rhomat + p_phi * rho_brine
                K_sat_wet_pred = gassmann_k_sat(p_kfr, p_kmat, k_brine, p_phi)
                M_wet = K_sat_wet_pred + 4/3 * mu_fixed
                if M_wet <= 0 or rho_wet_pred <= 0:
                    return 1e6
                vp_wet_pred = np.sqrt(M_wet / rho_wet_pred) * 1000
                vs_wet_pred = np.sqrt(mu_fixed / rho_wet_pred) * 1000

                # --- HC case ---
                rho_hc_pred = (1 - p_phi) * p_rhomat + p_phi * rho_fl_mix
                K_sat_hc_pred = gassmann_k_sat(p_kfr, p_kmat, k_fl_mix, p_phi)
                M_hc = K_sat_hc_pred + 4/3 * mu_fixed
                if M_hc <= 0 or rho_hc_pred <= 0:
                    return 1e6
                vp_hc_pred = np.sqrt(M_hc / rho_hc_pred) * 1000
                vs_hc_pred = np.sqrt(mu_fixed / rho_hc_pred) * 1000

                err = (
                    ((vp_wet_pred - vp_wet) / vp_wet)**2
                    + ((vs_wet_pred - vs_wet) / vs_wet)**2
                    + ((rho_wet_pred - rho_wet) / rho_wet)**2
                    + ((vp_hc_pred - vp_hc_orig) / vp_hc_orig)**2
                    + ((vs_hc_pred - vs_hc_orig) / vs_hc_orig)**2
                    + ((rho_hc_pred - rho_hc_bulk) / rho_hc_bulk)**2
                )
                return err

            bounds_de = [
                (rho_mat_mf * (1 - pct), min(rho_mat_mf * (1 + pct), 2.60)),
                (k_mat_mf * (1 - pct), k_mat_mf * (1 + pct)),
                (phi_mf * (1 - pct), phi_mf * (1 + pct)),
                (k_frame_mf * (1 - pct), k_frame_mf * (1 + pct)),
            ]

            de_result = differential_evolution(finetune_obj_shared, bounds_de,
                                                seed=42, maxiter=500, tol=1e-12,
                                                polish=True)

            rho_mat_ft = de_result.x[0]
            k_mat = de_result.x[1]
            phi_joint = de_result.x[2]
            k_frame = de_result.x[3]
        else:
            # 2-parameter fine-tuning: phi, K_frame only (K_mat locked)
            pct = 0.05
            k_mat_fixed = k_mat_mf

            def finetune_obj_2(params):
                p_phi, p_kfr = params

                if p_phi <= 0.01 or p_phi >= 0.60 or p_kfr <= 0:
                    return 1e6

                rho_wet_pred = (1 - p_phi) * rho_mat_fixed + p_phi * rho_brine
                K_sat_wet_pred = gassmann_k_sat(p_kfr, k_mat_fixed, k_brine, p_phi)
                M_wet = K_sat_wet_pred + 4/3 * mu_fixed
                if M_wet <= 0 or rho_wet_pred <= 0:
                    return 1e6
                vp_wet_pred = np.sqrt(M_wet / rho_wet_pred) * 1000
                vs_wet_pred = np.sqrt(mu_fixed / rho_wet_pred) * 1000

                rho_hc_pred = (1 - p_phi) * rho_mat_fixed + p_phi * rho_fl_mix
                K_sat_hc_pred = gassmann_k_sat(p_kfr, k_mat_fixed, k_fl_mix, p_phi)
                M_hc = K_sat_hc_pred + 4/3 * mu_fixed
                if M_hc <= 0 or rho_hc_pred <= 0:
                    return 1e6
                vp_hc_pred = np.sqrt(M_hc / rho_hc_pred) * 1000
                vs_hc_pred = np.sqrt(mu_fixed / rho_hc_pred) * 1000

                err = (
                    ((vp_wet_pred - vp_wet) / vp_wet)**2
                    + ((vs_wet_pred - vs_wet) / vs_wet)**2
                    + ((rho_wet_pred - rho_wet) / rho_wet)**2
                    + ((vp_hc_pred - vp_hc_orig) / vp_hc_orig)**2
                    + ((vs_hc_pred - vs_hc_orig) / vs_hc_orig)**2
                    + ((rho_hc_pred - rho_hc_bulk) / rho_hc_bulk)**2
                )
                return err

            bounds_de = [
                (phi_mf * (1 - pct), phi_mf * (1 + pct)),
                (k_frame_mf * (1 - pct), k_frame_mf * (1 + pct)),
            ]

            de_result = differential_evolution(finetune_obj_2, bounds_de,
                                                seed=42, maxiter=500, tol=1e-12,
                                                polish=True)

            phi_joint = de_result.x[0]
            k_frame = de_result.x[1]
            k_mat = k_mat_fixed
            rho_mat_ft = rho_mat_fixed

        mu_frame = mu_fixed
        misfit = de_result.fun
        phi = phi_joint
    else:
        # CONSTRAINED BACK-CALCULATION: standalone zones (A, B)
        # Optimize rho_mat within [2.55, 2.65] and K_mat within [8, 40]
        # rho_mat caps: should not exceed deeper group-derived values
        if row_id in ('A', 'B'):
            RHO_MAT_BOUNDS = (2.55, 2.58)
        else:
            RHO_MAT_BOUNDS = (2.55, 2.65)
        K_MAT_BOUNDS = (8.0, 40.0)

        # All standalone zones use high GOR (denominator), consistent with D1/D2/E2
        res = constrained_back_calculation(
            rho_wet, vp_wet, vs_wet,
            rho_hc_bulk, vp_hc_orig, vs_hc_orig,
            rho_brine, k_brine,
            rho_hc_fluid, k_hc_fluid,
            sw_hc=sw_hc_orig,
            fluid_type=fluid_type,
            mixing=mixing_law,
            rho_mat_bounds=RHO_MAT_BOUNDS,
            k_mat_bounds=K_MAT_BOUNDS)
        phi_joint, k_frame, mu_frame, k_mat, rho_mat_constrained, misfit, _ = res
        phi = phi_joint

    # Forward model check: predict HC Vp at original Sw
    rho_fl_mix_orig = sw_hc_orig * rho_brine + (1 - sw_hc_orig) * rho_hc_fluid
    if fluid_type == 'GAS':
        k_fl_mix_orig = percolation_fluid_modulus(sw_hc_orig, k_brine, k_hc_fluid)
    else:
        k_fl_mix_orig = reuss_fluid_modulus(sw_hc_orig, k_brine, k_hc_fluid)
    # Use fine-tuned rho_mat if available, constrained optimum for standalone zones
    if row_id in multi_fluid_results:
        rho_mat = rho_mat_ft
    else:
        rho_mat = rho_mat_constrained
    rho_hc_pred = (1 - phi) * rho_mat + phi * rho_fl_mix_orig
    k_sat_hc_pred = gassmann_k_sat(k_frame, k_mat, k_fl_mix_orig, phi)
    vp_hc_pred = np.sqrt((k_sat_hc_pred + 4/3 * mu_frame) / rho_hc_pred) * 1000

    # --- FORWARD SIMULATION (New Sw = 15%) ---
    target_sw = 0.15

    # New Fluid Mix Properties
    rho_fl_mix_new = target_sw * rho_brine + (1 - target_sw) * rho_hc_fluid
    if fluid_type == 'GAS':
        k_fl_mix_new = percolation_fluid_modulus(target_sw, k_brine, k_hc_fluid)
    else:
        k_fl_mix_new = reuss_fluid_modulus(target_sw, k_brine, k_hc_fluid)

    # New Bulk Density
    rho_new = (1 - phi) * rho_mat + phi * rho_fl_mix_new

    # New K_sat (Gassmann)
    k_sat_new = gassmann_k_sat(k_frame, k_mat, k_fl_mix_new, phi)

    # New Velocities (with safety checks)
    M_new = k_sat_new + 4/3 * mu_frame
    if M_new > 0 and rho_new > 0:
        vp_new = np.sqrt(M_new / rho_new) * 1000
    else:
        vp_new = vp_hc_orig  # Fallback to original

    if mu_frame > 0 and rho_new > 0:
        vs_new = np.sqrt(mu_frame / rho_new) * 1000
    else:
        vs_new = vs_hc_orig

    # Collect data
    plot_data['depth'].append(depth_m)
    plot_data['type'].append(fluid_type)
    plot_data['phi'].append(phi_density)
    plot_data['phi_joint'].append(phi_joint)
    plot_data['k_frame'].append(k_frame)
    plot_data['k_mat'].append(k_mat)
    plot_data['mu_frame'].append(mu_frame)
    plot_data['rho_mat'].append(rho_mat)
    plot_data['vp_orig'].append(vp_hc_orig)
    plot_data['vp_pred'].append(vp_hc_pred)
    plot_data['vp_new'].append(vp_new)
    plot_data['rho_orig'].append(rho_hc_bulk)
    plot_data['rho_new'].append(rho_new)
    plot_data['misfit'].append(misfit)
    plot_data['id'].append(row_id)
    plot_data['temp_c'].append(temp_c)
    plot_data['pressure_mpa'].append(pore_pressure_mpa)
    # Additional fields for detailed report
    plot_data['rho_brine'].append(rho_brine)
    plot_data['k_brine'].append(k_brine)
    plot_data['rho_hc_fluid'].append(rho_hc_fluid)
    plot_data['k_hc_fluid'].append(k_hc_fluid)
    plot_data['rho_fl_mix'].append(rho_fl_mix_orig)
    plot_data['k_fl_mix'].append(k_fl_mix_orig)
    plot_data['vp_wet'].append(vp_wet)
    plot_data['vs_wet'].append(vs_wet)
    plot_data['rho_wet'].append(rho_wet)
    plot_data['vs_hc'].append(vs_hc_orig)
    plot_data['gor'].append(gor)

    # Print Comparison
    print(f"{row_id:<4} {fluid_type:<4} {depth_m:>5.0f} {temp_c:>5.1f} {pore_pressure_mpa:>6.1f} | "
        f"{phi_density*100:>4.1f}% {phi_joint*100:>4.1f}% | "
        f"{k_frame:>5.2f} {k_mat:>5.1f} {misfit:>6.2f} | "
        f"{vp_hc_orig:>5.0f} {vp_hc_pred:>6.0f} {vp_new:>6.0f} | "
        f"{rho_hc_bulk:>6.2f} {rho_new:>6.2f}")

# Print summary statistics
print("-" * 100)
vp_errors = [abs(plot_data['vp_pred'][i] - plot_data['vp_orig'][i]) for i in range(len(plot_data['id']))]
print(f"\nVp Prediction Quality (obs vs model at Sw=30%):")
print(f"  Mean absolute error: {np.mean(vp_errors):.0f} m/s")
print(f"  Max absolute error:  {np.max(vp_errors):.0f} m/s")
print(f"  Mean misfit:         {np.mean(plot_data['misfit']):.2f}")

# --- PLOTTING ---
# Colors: Gas = red (#E31A1C), Oil = green (#33A02C)
GAS_COLOR = '#E31A1C'  # Red for gas
OIL_COLOR = '#33A02C'  # Green for oil

fig, axs = plt.subplots(1, 2, figsize=(12, 6))

# Helper to split by type
gas_indices = [i for i, t in enumerate(plot_data['type']) if t == 'GAS']
oil_indices = [i for i, t in enumerate(plot_data['type']) if t == 'OIL']

# Panel labels
panel_labels = ['(a)', '(b)']

def plot_depth_y(ax, x_key, title, xlabel, annotate=True, panel_label=None):
    # Gas
    ax.scatter([plot_data[x_key][i] for i in gas_indices],
            [plot_data['depth'][i] for i in gas_indices],
            c=GAS_COLOR, label='Gas', s=80, edgecolors='k')
    # Oil
    ax.scatter([plot_data[x_key][i] for i in oil_indices],
            [plot_data['depth'][i] for i in oil_indices],
            c=OIL_COLOR, label='Oil', s=80, edgecolors='k')
    ax.set_xlabel(xlabel, fontsize=16)
    ax.set_ylabel('Depth (m)', fontsize=16)
    ax.tick_params(axis='both', labelsize=14)
    ax.invert_yaxis()
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.legend(loc='upper right', fontsize=14)
    if panel_label:
        # Place panel label outside frame at lower left
        ax.text(-0.12, -0.12, panel_label, transform=ax.transAxes, fontsize=12,
            fontweight='bold', va='top', ha='left')
    if annotate:
        for i, txt in enumerate(plot_data['id']):
            ax.annotate(txt, (plot_data[x_key][i], plot_data['depth'][i]), fontsize=9)

# 1. Porosity comparison (density vs joint)
ax = axs[0]
ax.scatter([plot_data['phi'][i]*100 for i in gas_indices],
        [plot_data['phi_joint'][i]*100 for i in gas_indices],
        c=GAS_COLOR, label='Gas', marker='o', s=64, edgecolors='k')
ax.scatter([plot_data['phi'][i]*100 for i in oil_indices],
        [plot_data['phi_joint'][i]*100 for i in oil_indices],
        c=OIL_COLOR, label='Oil', marker='s', s=64, edgecolors='k')
ax.plot([0, 60], [0, 60], 'k--', alpha=0.5, label='1:1 line')
ax.set_xlabel('Density-based Porosity (%)', fontsize=16)
ax.set_ylabel('Back-Calculation Porosity (%)', fontsize=16)
ax.tick_params(axis='both', labelsize=14)
ax.grid(True, linestyle='--', alpha=0.6)
ax.legend(loc='lower right', fontsize=14)  # Lower right for 1:1 line plot
# Place panel label outside frame at lower left
ax.text(-0.12, -0.12, '(a)', transform=ax.transAxes, fontsize=16, fontweight='bold', va='top', ha='left')
for i, txt in enumerate(plot_data['id']):
    ax.annotate(txt, (plot_data['phi'][i]*100, plot_data['phi_joint'][i]*100),
                xytext=(-15, 5), textcoords='offset points', fontsize=12)

# 3. Vp prediction quality
ax = axs[1]
ax.scatter([plot_data['vp_orig'][i] for i in gas_indices],
        [plot_data['vp_pred'][i] for i in gas_indices],
        c=GAS_COLOR, label='Gas', marker='o',s=80, edgecolors='k')
ax.scatter([plot_data['vp_orig'][i] for i in oil_indices],
        [plot_data['vp_pred'][i] for i in oil_indices],
        c=OIL_COLOR, label='Oil', marker='s', s=80, edgecolors='k')
vp_range = [min(plot_data['vp_orig']), max(plot_data['vp_orig'])]
ax.plot(vp_range, vp_range, 'k--', alpha=0.5, label='1:1 line')
ax.set_xlabel('Observed Vp (m/s)', fontsize=16)
ax.set_ylabel('Predicted Vp (m/s)', fontsize=16)
ax.tick_params(axis='both', labelsize=14)
ax.grid(True, linestyle='--', alpha=0.6)
ax.legend(loc='lower right', fontsize=14)  # Lower right for 1:1 line plot
# Place panel label outside frame at lower left
ax.text(-0.12, -0.12, '(b)', transform=ax.transAxes, fontsize=16, fontweight='bold', va='top', ha='left')
for i, txt in enumerate(plot_data['id']):
    ax.annotate(txt, (plot_data['vp_orig'][i], plot_data['vp_pred'][i]),
                xytext=(-15, 5), textcoords='offset points', fontsize=12)

plt.tight_layout()
plot_path = os.path.join(OUTPUT_DIR, 'rock_physics_analysis.png')
plt.savefig(plot_path, dpi=300)
plt.savefig(plot_path.replace('.png', '.svg'))
print(f"\nPlot saved to {plot_path}")

# Save results to CSV for use by other scripts
# NOTE: Temp_C and Pressure_MPa columns contain values used for back-calculation
# (Martin's uniform T=93.3°C if USE_MARTIN_TEMP_FOR_BACKCALC=True)
# Forward simulations should calculate depth-dependent T from Depth_m
output_csv = os.path.join(TABLES_DIR, 'zone_properties.csv')
with open(output_csv, 'w', newline='') as f:
    writer = csv.writer(f)
    # Header - Temp_C is back-calculation T, not for forward simulation
    writer.writerow(['ID', 'Type', 'Depth_m', 'Temp_C_backcalc', 'Pressure_MPa',
                    'Phi', 'K_frame_GPa', 'Mu_frame_GPa', 'K_mat_GPa',
                    'Rho_mat_gcc', 'Vp_obs_ms', 'Vp_pred_ms', 'Misfit'])

    for i in range(len(plot_data['id'])):
        rho_mat = plot_data['rho_mat'][i]

        writer.writerow([
            plot_data['id'][i],
            plot_data['type'][i],
            plot_data['depth'][i],
            plot_data['temp_c'][i],
            plot_data['pressure_mpa'][i],
            plot_data['phi_joint'][i],
            plot_data['k_frame'][i],
            plot_data['mu_frame'][i],
            plot_data['k_mat'][i],
            rho_mat,
            plot_data['vp_orig'][i],
            plot_data['vp_pred'][i],
            plot_data['misfit'][i]
        ])

print(f"\nZone properties saved to {output_csv}")

# Generate detailed text report
write_detailed_report(plot_data, os.path.join(TABLES_DIR, 'zone_properties.txt'))


