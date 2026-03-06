#!/usr/bin/env python3
"""
Build classification_zone.npz from Marmousi2 SEGY files (full model, no cropping).

This script reads the original Marmousi2 elastic model SEGY files, assigns
lithology labels via region growing, then splits HC zones into individual
reservoir zones (A, B, C1-C4, D1-D2, E1-E2). The output classification_zone.npz
is shipped with the repository — users do NOT need to run this script.

To re-run, download the Marmousi2 1.25m SEGY files from:
    https://www.agl.uh.edu/downloads/downloads.htm
and place them in the data/ directory:
    data/MODEL_P-WAVE_VELOCITY_1.25m.segy
    data/MODEL_S-WAVE_VELOCITY_1.25m.segy
    data/MODEL_DENSITY_1.25m.segy

Reference:
    Martin, G.S., Wiley, R., & Marfurt, K.J. (2006).
    Marmousi2: An elastic upgrade for Marmousi.
    The Leading Edge, 25(2), 156-166.
"""

import os
import numpy as np
import pandas as pd
import struct
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.colors import ListedColormap
from matplotlib.legend import Legend
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
import matplotlib.font_manager as fm
from scipy.interpolate import interp1d
from collections import deque
import matplotlib as mpl
mpl.rcParams['font.family'] = 'serif'
mpl.rcParams['mathtext.fontset'] = 'dejavuserif'

# Process each layer with region growing (per segment)
vp_tolerance = 20  # Vp tolerance in m/s (increased for better coverage)
vs_tolerance = 10  # Vs tolerance in m/s
density_tolerance = 0.05  # Density tolerance in g/cm³
x_tolerance = 1.5  # X boundary tolerance in m (to handle grid discretization)
z_tolerance = 1.5  # Z boundary tolerance in m (to handle grid discretization, min grid spacing)


def ibm_to_ieee(ibm_array):
    """Convert array of big-endian IBM 360 floats (as uint32) to IEEE float32.

    IBM float: sign(1) + exponent(7, base-16, biased by 64) + mantissa(24).
    The 24-bit mantissa matches float32 precision, so float64 is unnecessary.
    """
    sign = (ibm_array >> 31).astype(np.int8)
    exponent = ((ibm_array >> 24) & 0x7F).astype(np.int32)
    mantissa = (ibm_array & 0x00FFFFFF).astype(np.float64)

    result = (mantissa / 2**24) * np.power(16.0, (exponent - 64).astype(np.float64))
    result[sign == 1] *= -1
    result[mantissa == 0] = 0.0
    return result.astype(np.float32)


def load_segy_grid(filepath):
    """Read Marmousi2 SEGY file into (n_depth, n_traces) numpy array.

    Handles IBM float (format code 1) used in the Marmousi2 SEGY files.
    """
    with open(filepath, 'rb') as f:
        # Read binary header for dimensions
        f.seek(3200)  # skip text header
        bin_header = f.read(400)
        n_samples = struct.unpack('>H', bin_header[20:22])[0]   # bytes 3220-3221
        sample_interval = struct.unpack('>H', bin_header[16:18])[0]  # bytes 3216-3217

        # Read all trace data
        f.seek(3600)  # start of traces
        trace_size = 240 + n_samples * 4
        remaining = f.read()
        n_traces = len(remaining) // trace_size

        grid = np.zeros((n_samples, n_traces), dtype=np.float32)
        for i in range(n_traces):
            offset = i * trace_size + 240  # skip trace header
            raw = np.frombuffer(remaining[offset:offset + n_samples * 4], dtype='>u4')
            grid[:, i] = ibm_to_ieee(raw)

    return grid, n_samples, n_traces, sample_interval


def interpolate_horizon(x_target, x_data, z_data, kind='quadratic'):
    """
    Interpolate horizon Z values to target X coordinates.
    Uses cubic interpolation with linear extrapolation for out-of-bounds.
    Falls back to linear if not enough points for cubic.
    """
    if len(x_data) < 4:
        return np.interp(x_target, x_data, z_data)

    try:
        f = interp1d(x_data, z_data, kind=kind, fill_value='extrapolate')
        return f(x_target)
    except:
        return np.interp(x_target, x_data, z_data)

def plot_horizons_on_axes(ax, horizons_df):
    """
    Plots horizons on the given axes, handling segments correctly.
    Connects points within segments but breaks lines between disjoint segments.
    Labels the longest segment of each horizon.
    Uses Red, Green, Blue columns from the CSV for horizon colors.
    Uses different marker shapes for each segment number.
    """
    # Define marker shapes to cycle through for different segments
    markers = ['o', 's', '^', 'D', 'v', '<', '>', 'p', 'h', '*']

    for horizon_name in horizons_df['Horizon name'].unique():
        h_subset = horizons_df[horizons_df['Horizon name'] == horizon_name]

        # Get the RGB color from the first row of this horizon
        r = h_subset['Red'].iloc[0]
        g = h_subset['Green'].iloc[0]
        b = h_subset['Blue'].iloc[0]
        color = (r, g, b)

        for segment in h_subset['Segment'].unique():
            h_data = h_subset[h_subset['Segment'] == segment].sort_values('X')
            marker = markers[segment % len(markers)]
            ax.plot(h_data['X'], h_data['Z'], linestyle='-',#marker=marker,
                    linewidth=0.1, ms=0.5, color=color, alpha=0.6)

        if len(h_subset) > 0:
            longest_seg_data = None
            max_len = -1
            for segment in h_subset['Segment'].unique():
                seg_data = h_subset[h_subset['Segment'] == segment]
                if len(seg_data) > max_len:
                    max_len = len(seg_data)
                    longest_seg_data = seg_data.sort_values('X')

def add_hc_zone_labels(ax, x_coords, z_coords):
    """
    Add HC zone labels (A, B, C1-C4, D1-D2, E1-E2) to plot.
    Labels are offset from centroids to avoid overlap.
    """
    x_min, x_max = x_coords.min(), x_coords.max()
    z_min, z_max = z_coords.min(), z_coords.max()

    # (dx, dz) offsets in metres: positive dz = label below centroid
    label_offsets = {
        'A':  (0,    -200),
        'B':  (0,     150),
        'C1': (0,    -250),
        'C2': (0,     250),
        'C3': (0,    -250),
        'C4': (0,    -250),
        'D1': (0,     250),
        'D2': (0,     250),
        'E1': (0,    -250),
        'E2': (0,     250),
    }

    for zone_id, props in HC_ZONE_CENTROIDS.items():
        x, z = props['x'], props['z']
        dx, dz = label_offsets.get(zone_id, (0, 0))
        x_label = x + dx
        z_label = z + dz

        if x_min <= x <= x_max and z_min <= z <= z_max:
            if props['type'] == 'gas':
                facecolor = '#E31A1C'  # Red for gas
            else:
                facecolor = '#33A02C'  # Green for oil

            ax.annotate(zone_id, (x_label, z_label), fontsize=14,
                       ha='center', va='center', color='white',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor=facecolor,
                                alpha=0.9, edgecolor='black', linewidth=0.5))


def add_scale_bar(ax, x_coords, z_coords, length_m=1000, location='lower right'):
    """
    Add a scale bar to the plot.
    """
    fontprops = fm.FontProperties(size=10)
    scalebar = AnchoredSizeBar(ax.transData,
                               length_m, f'{length_m} m', location,
                               pad=0.5,
                               color='black',
                               frameon=True,
                               size_vertical=20,
                               fontproperties=fontprops)
    ax.add_artist(scalebar)


# Paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(PROJECT_DIR, 'data')
OUTPUT_DIR = os.path.join(PROJECT_DIR, 'output')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load data directly from Marmousi2 SEGY files (full model, no cropping)
print("Loading Marmousi2 SEGY files...")
vp_grid, n_depth, n_traces, _ = load_segy_grid(os.path.join(DATA_DIR, 'MODEL_P-WAVE_VELOCITY_1.25m.segy'))
vs_grid, _, _, _ = load_segy_grid(os.path.join(DATA_DIR, 'MODEL_S-WAVE_VELOCITY_1.25m.segy'))
density_grid, _, _, _ = load_segy_grid(os.path.join(DATA_DIR, 'MODEL_DENSITY_1.25m.segy'))
z_coords = np.linspace(0.0, 3500.0, n_depth, dtype=np.float32)
x_coords = np.linspace(0, 17000, n_traces, dtype=np.float32)

print(f"Grid shape: {vp_grid.shape} (depth x traces)")

# Load horizons and layers from original CSVs
horizons_df = pd.read_csv(os.path.join(DATA_DIR, 'FINAL_HORIZONS_GX2.csv'))
layers_df = pd.read_csv(os.path.join(DATA_DIR, 'layers_properties.csv'))

print(f"X range: {x_coords.min():.2f} - {x_coords.max():.2f} m")
print(f"Z range: {z_coords.min():.2f} - {z_coords.max():.2f} m")

# Print layer info
print("\nLayer properties:")
print(layers_df[['Layer Number', 'Horizon at base', 'Horizon at top', 'Rock Type', 'Fluid', 'Vo', 'k']].to_string(index=False))

# Get horizon data for plotting
print("\nHorizons in data:")
for horizon_name in horizons_df['Horizon name'].unique():
    h_data = horizons_df[horizons_df['Horizon name'] == horizon_name]
    print(f"  {horizon_name}: {len(h_data)} points")

# Physical property grids already loaded as numpy arrays from SEGY files

# =============================================================================
# UNIFIED CLASSIFICATION: rock_type + fluid combination
# =============================================================================
# Classification categories:
# 0 = unclassified (will become shale as default background)
# 1 = shale
# 2 = wet sand (sandstone, water)
# 3 = gas sand (sandstone, gas)
# 4 = oil sand (sandstone, oil)
# 5 = water
# 6 = marl
# 7 = salt

CLASS_NAMES = {
    0: 'unclassified',
    1: 'shale',
    2: 'wet sand',
    3: 'gas sand',
    4: 'oil sand',
    5: 'water',
    6: 'marl',
    7: 'salt',
}

# Map (rock_type, fluid) -> class value
CLASS_MAP = {
    ('shale', 'water'): 1,
    ('sandstone', 'water'): 2,
    ('sandstone', 'gas'): 3,
    ('sandstone', 'oil'): 4,
    ('water', 'water'): 5,
    ('marl', 'water'): 6,
    ('salt', 'water'): 7,
}

# Colors: Gas = red, Oil = green, Wet sand = yellow
CLASS_COLORS = {
    0: '#D3D3D3',        # unclassified - light gray
    1: '#D3D3D3',        # shale - gray
    2: '#FFFF99',        # wet sand - light yellow
    3: '#E31A1C',        # gas sand - red
    4: '#33A02C',        # oil sand - green
    5: '#99FFFF',        # water - cyan
    6: '#FFCC99',        # marl - light orange/peach
    7: '#CCCCFF',        # salt - light purple/lavender
}

# HC Zone centroids for labeling (based on actual classification regions)
HC_ZONE_CENTROIDS = {
    'A':  {'x': 3000,  'z': 1075, 'type': 'gas'},
    'B':  {'x': 3789,  'z': 1727, 'type': 'oil'},
    'C1': {'x': 8621,  'z': 1279, 'type': 'gas'},
    'C2': {'x': 8675,  'z': 1313, 'type': 'gas'},
    'C3': {'x': 10342, 'z': 1152, 'type': 'gas'},
    'C4': {'x': 10857, 'z': 2039, 'type': 'gas'},
    'D1': {'x': 9394,  'z': 1905, 'type': 'oil'},
    'D2': {'x': 10100, 'z': 2001, 'type': 'oil'},
    'E1': {'x': 10627, 'z': 2978, 'type': 'gas'},
    'E2': {'x': 10706, 'z': 3018, 'type': 'oil'},
}

# =============================================================================
# ZONE-LEVEL CLASSIFICATION (fine-grained HC zone IDs)
# =============================================================================
# Zone mask IDs: 0=unclassified, 1=shale, 2=wet sand, 3=water, 4=marl, 5=salt,
#                10-19=individual HC zones

MARMOUSI_ZONES = {
    'A':  {'depth': 1080, 'vp_hc': 1028, 'rho_hc': 1.59, 'phi': 0.501, 'type': 'Gas'},
    'B':  {'depth': 1700, 'vp_hc': 1640, 'rho_hc': 1.85, 'phi': 0.248, 'type': 'Oil'},
    'C1': {'depth': 1250, 'vp_hc': 1770, 'rho_hc': 1.77, 'phi': 0.415, 'type': 'Gas'},
    'C2': {'depth': 1300, 'vp_hc': 2131, 'rho_hc': 1.86, 'phi': 0.371, 'type': 'Gas'},
    'C3': {'depth': 1150, 'vp_hc': 1584, 'rho_hc': 1.72, 'phi': 0.428, 'type': 'Gas'},
    'C4': {'depth': 1900, 'vp_hc': 2783, 'rho_hc': 2.03, 'phi': 0.290, 'type': 'Gas'},
    'D1': {'depth': 1900, 'vp_hc': 2874, 'rho_hc': 2.14, 'phi': 0.187, 'type': 'Oil'},
    'D2': {'depth': 1900, 'vp_hc': 2874, 'rho_hc': 2.14, 'phi': 0.187, 'type': 'Oil'},
    'E1': {'depth': 3000, 'vp_hc': 4045, 'rho_hc': 2.36, 'phi': 0.137, 'type': 'Gas'},
    'E2': {'depth': 3050, 'vp_hc': 4123, 'rho_hc': 2.41, 'phi': 0.075, 'type': 'Oil'},
}

ZONE_CLASS_IDS = {
    'A': 10, 'B': 11, 'C1': 12, 'C2': 13, 'C3': 14, 'C4': 15,
    'D1': 16, 'D2': 17, 'E1': 18, 'E2': 19,
}

# Map lithology IDs (0-7) to zone-level IDs (0-5) for non-HC classes
LITHOLOGY_TO_ZONE = {
    0: 0,  # unclassified
    1: 1,  # shale
    2: 2,  # wet sand
    5: 3,  # water
    6: 4,  # marl
    7: 5,  # salt
}


def match_zone(depth, vp, density, fluid_type='gas', x=None):
    """
    Match a cell to the closest known Marmousi2 HC zone.

    D1/D2 share identical properties — disambiguated by X coordinate:
      X <= 9700 -> D1, X > 9700 -> D2
    """
    best_match = None
    best_score = float('inf')
    target_type = 'Gas' if fluid_type.lower() == 'gas' else 'Oil'

    for zone_id, props in MARMOUSI_ZONES.items():
        if props['type'] != target_type:
            continue
        if zone_id == 'D2':
            continue

        depth_diff = abs(depth - props['depth']) / 500.0
        vp_diff = abs(vp - props['vp_hc']) / 500.0
        rho_diff = abs(density - props['rho_hc']) / 0.3

        score = depth_diff + vp_diff + rho_diff
        if score < best_score:
            best_score = score
            best_match = zone_id

    if best_match == 'D1' and x is not None and x > 9700:
        best_match = 'D2'

    return best_match, best_score

# Create unified lithology mask (values 0-7, uint8 is sufficient)
lithology_mask = np.zeros_like(vp_grid, dtype=np.uint8)

# Build layer info from layers_df
layer_infos = []
for _, layer in layers_df.iterrows():
    rock_type = layer['Rock Type'].lower() if isinstance(layer['Rock Type'], str) else str(layer['Rock Type']).lower()
    fluid = layer['Fluid'].lower() if isinstance(layer['Fluid'], str) else str(layer['Fluid']).lower()
    horizon_top = 'H' + str(layer['Horizon at top']).zfill(3)
    horizon_base = 'H' + str(layer['Horizon at base']).zfill(3)

    # Get Vo and k
    vo = layer['Vo']
    k = layer['k']

    # Convert to float if possible
    if isinstance(vo, (int, float)):
        vo = float(vo)
    elif isinstance(vo, str) and vo.replace('.', '').replace('-', '').isdigit():
        vo = float(vo)
    else:
        vo = None

    if isinstance(k, (int, float)):
        k = float(k)
    elif isinstance(k, str) and k.replace('.', '').replace('-', '').isdigit():
        k = float(k)
    else:
        k = 0.0

    # Get Vs and Density - check if explicit values or transform
    vs_val = layer['Vs']
    density_val = layer['Density']

    # Parse Vs - if it's "Vs transform", set to None but flag for sand transform
    vs_use_sand_transform = False
    if isinstance(vs_val, (int, float)):
        vs = float(vs_val)
    elif isinstance(vs_val, str):
        vs_str = vs_val.strip()
        if 'transform' in vs_str.lower():
            vs = None
            # Use sand transform equation if rock type is sandstone
            if rock_type == 'sandstone':
                vs_use_sand_transform = True
        else:
            try:
                vs = float(vs_str)
            except ValueError:
                vs = None
    else:
        vs = None

    # Parse Density - if it's "ρ transform", set to None but flag for sand transform
    density_use_sand_transform = False
    if isinstance(density_val, (int, float)):
        density = float(density_val)
    elif isinstance(density_val, str):
        density_str = density_val.strip()
        if 'transform' in density_str.lower():
            density = None
            # Use sand transform equation if rock type is sandstone
            if rock_type == 'sandstone':
                density_use_sand_transform = True
        else:
            try:
                density = float(density_str)
            except ValueError:
                density = None
    else:
        density = None

    # Get class value
    class_value = CLASS_MAP.get((rock_type, fluid), 0)

    layer_infos.append({
        'layer_name': layer['Layer Number'],
        'rock_type': rock_type,
        'fluid': fluid,
        'vo': vo,
        'k': k,
        'vs': vs,
        'density': density,
        'vs_use_sand_transform': vs_use_sand_transform,
        'density_use_sand_transform': density_use_sand_transform,
        'class_value': class_value,
        'horizon_top': horizon_top,
        'horizon_base': horizon_base
    })

print("\nLayer classifications:")
for info in layer_infos:
    class_name = CLASS_NAMES.get(info['class_value'], 'unknown')
    print(f"  {info['layer_name']}: {info['rock_type']}/{info['fluid']} -> class {info['class_value']} ({class_name})")

# Precompute horizon boundaries for each layer (per segment)
for layer in layer_infos:
    h_top_all = horizons_df[horizons_df['Horizon name'] == layer['horizon_top']]
    h_base_all = horizons_df[horizons_df['Horizon name'] == layer['horizon_base']]

    # Get unique segments for top and base horizons
    top_segments = h_top_all['Segment'].unique() if len(h_top_all) > 0 else []
    base_segments = h_base_all['Segment'].unique() if len(h_base_all) > 0 else []

    # Store per-segment data
    layer['segments'] = []

    # Process each segment separately
    for seg in base_segments:
        h_base_seg = h_base_all[h_base_all['Segment'] == seg].sort_values('X')
        base_x_min, base_x_max = h_base_seg['X'].min(), h_base_seg['X'].max()

        for top_seg in top_segments:
            h_top_seg = h_top_all[h_top_all['Segment'] == top_seg].sort_values('X')
            top_x_min, top_x_max = h_top_seg['X'].min(), h_top_seg['X'].max()

            # Check if segments overlap in X
            if base_x_max >= top_x_min and top_x_max >= base_x_min:
                x_min = max(base_x_min, top_x_min)
                x_max = min(base_x_max, top_x_max)
                x_range_mask = (x_coords >= x_min) & (x_coords <= x_max)
                x_range_indices = np.where(x_range_mask)[0]

                if len(x_range_indices) > 0:
                    # Combine seed points from both top and base horizons
                    seed_x = np.concatenate([h_base_seg['X'].values, h_top_seg['X'].values])
                    seed_z = np.concatenate([h_base_seg['Z'].values, h_top_seg['Z'].values])
                    seg_data = {
                        'seed_x': seed_x,
                        'seed_z': seed_z,
                        'z_top_interp': interpolate_horizon(x_coords, h_top_seg['X'].values, h_top_seg['Z'].values),
                        'z_base_interp': interpolate_horizon(x_coords, h_base_seg['X'].values, h_base_seg['Z'].values),
                        'x_min': x_min,
                        'x_max': x_max,
                        'x_range_indices': x_range_indices
                    }
                    layer['segments'].append(seg_data)


print("\nRegion growing:")
for layer in layer_infos:
    if layer['vo'] is None or len(layer['segments']) == 0:
        continue

    # Skip shale - it will be filled as background after water
    if layer['class_value'] == 1:
        print(f"  {layer['layer_name']} ({layer['rock_type']}/{layer['fluid']}): skipped (filled as background)")
        continue

    class_value = layer['class_value']
    vo = layer['vo']
    k = layer['k'] if layer['k'] is not None else 0
    vs_expected = layer['vs']  # None if "Vs transform", explicit value otherwise
    density_expected = layer['density']  # None if "ρ transform", explicit value otherwise
    vs_use_sand_transform = layer['vs_use_sand_transform']
    density_use_sand_transform = layer['density_use_sand_transform']

    total_seeds = 0
    total_filled = 0

    # Process each segment separately
    for seg_data in layer['segments']:
        # Find seed points from horizon for this segment
        # For each horizon node, plant 4 seeds: below, above, left, right
        seed_indices = set()
        for sx, sz in zip(seg_data['seed_x'], seg_data['seed_z']):
            i = np.argmin(np.abs(x_coords - sx))
            j = np.argmin(np.abs(z_coords - sz))

            # Try 8 neighbors around the node (cardinal + diagonal)
            # plus the node itself
            for dj, di in [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (-1, -1), (-1, 1), (1, -1), (1, 1)]:
                ni, nj = i + di, j + dj
                if nj < 0 or nj >= len(z_coords) or ni < 0 or ni >= len(x_coords):
                    continue
                # Check if within segment X range (with tolerance)
                if seg_data['x_min'] - x_tolerance <= x_coords[ni] <= seg_data['x_max'] + x_tolerance:
                    z = z_coords[nj]
                    z_min = min(seg_data['z_top_interp'][ni], seg_data['z_base_interp'][ni])
                    z_max = max(seg_data['z_top_interp'][ni], seg_data['z_base_interp'][ni])
                    # Use z_tolerance for seed planting to handle floating point / grid discretization
                    if z_min - z_tolerance <= z <= z_max + z_tolerance:
                        seed_indices.add((nj, ni))

        total_seeds += len(seed_indices)

        # Region growing from seed points
        visited = set()
        queue = deque(seed_indices)

        while queue:
            j, i = queue.popleft()

            if (j, i) in visited:
                continue
            visited.add((j, i))

            if j < 0 or j >= len(z_coords) or i < 0 or i >= len(x_coords):
                continue

            # Z boundary check removed - let property matching control growth
            z = z_coords[j]

            # Calculate expected Vp: Vp(z) = Vo + k * z
            expected_vp = vo + k * z
            grid_vp = vp_grid[j, i]

            # Check if Vp matches (within tolerance)
            vp_matches = abs(grid_vp - expected_vp) < vp_tolerance

            # Check Vs if explicit value is given (not "Vs transform")
            if vs_expected is not None:
                grid_vs = vs_grid[j, i]
                vs_matches = abs(grid_vs - vs_expected) < vs_tolerance
            elif vs_use_sand_transform:
                # Sand transform: Vs = 0.804 * Vp - 856
                grid_vs = vs_grid[j, i]
                expected_vs_from_vp = 0.804 * grid_vp - 856
                vs_matches = abs(grid_vs - expected_vs_from_vp) < vs_tolerance
            else:
                vs_matches = True  # No explicit Vs, skip this check

            # Check Density if explicit value is given (not "ρ transform")
            if density_expected is not None:
                grid_density = density_grid[j, i]
                density_matches = abs(grid_density - density_expected) < density_tolerance
            elif density_use_sand_transform:
                # Sand transform: Density = 0.2736 * Vp^0.261
                grid_density = density_grid[j, i]
                expected_density_from_vp = 0.2736 * (grid_vp ** 0.261)
                density_matches = abs(grid_density - expected_density_from_vp) < density_tolerance
            else:
                density_matches = True  # No explicit Density, skip this check

            # All specified parameters must match
            if vp_matches and vs_matches and density_matches:
                lithology_mask[j, i] = class_value
                total_filled += 1

                # Add neighbors to queue (8-connectivity: cardinal + diagonal)
                for dj, di in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]:
                    nj, ni = j + dj, i + di
                    if (nj, ni) not in visited:
                        if 0 <= nj < len(z_coords) and 0 <= ni < len(x_coords):
                            queue.append((nj, ni))

    # Show which parameters are being matched
    match_params = ['Vp']
    if vs_expected is not None:
        match_params.append(f'Vs={vs_expected}')
    elif vs_use_sand_transform:
        match_params.append('Vs=0.804*Vp-856')
    if density_expected is not None:
        match_params.append(f'ρ={density_expected}')
    elif density_use_sand_transform:
        match_params.append('ρ=0.2736*Vp^0.261')
    match_str = '+'.join(match_params)
    print(f"  {layer['layer_name']} ({layer['rock_type']}/{layer['fluid']}): {total_seeds} seeds, {total_filled} cells filled, {len(layer['segments'])} segments [{match_str}]")

# Fill area above H001-wb (water bottom) as water (class 5)
h_wb = horizons_df[horizons_df['Horizon name'].str.contains('wb', case=False)]
water_bottom_z = None

if len(h_wb) > 0:
    # Use water bottom from horizons
    h_wb_sorted = h_wb.sort_values('X')
    z_wb_interp = interpolate_horizon(x_coords, h_wb_sorted['X'].values, h_wb_sorted['Z'].values)
    water_bottom_z = z_wb_interp
    print(f"Using water bottom from horizons (H001-wb)")
else:
    # H001-wb not found - try to read from original file
    original_horizons_path = os.path.join(DATA_DIR, 'FINAL_HORIZONS_GX2.csv')
    if os.path.exists(original_horizons_path):
        original_horizons = pd.read_csv(original_horizons_path)
        h_wb_orig = original_horizons[original_horizons['Horizon name'].str.contains('wb', case=False)]
        if len(h_wb_orig) > 0:
            h_wb_sorted = h_wb_orig.sort_values('X')
            z_wb_interp = interpolate_horizon(x_coords, h_wb_sorted['X'].values, h_wb_sorted['Z'].values)
            water_bottom_z = z_wb_interp
            print(f"Using water bottom from original horizons file (Z ~{z_wb_interp.mean():.1f}m)")

    # Fallback: use known Marmousi water bottom depth (450m)
    if water_bottom_z is None:
        water_bottom_z = np.full_like(x_coords, 450.0)
        print(f"Using default water bottom depth (Z = 450m)")

if water_bottom_z is not None:
    # Fill all cells above water bottom as water
    water_count = 0
    for i in range(len(x_coords)):
        z_wb = water_bottom_z[i] if hasattr(water_bottom_z, '__len__') else water_bottom_z
        for j in range(len(z_coords)):
            if z_coords[j] < z_wb:  # Above water bottom (smaller depth = shallower)
                if lithology_mask[j, i] == 0:  # Only fill unclassified
                    lithology_mask[j, i] = 5  # water class
                    water_count += 1
    print(f"Filled {water_count} cells above water bottom as water")

# Fill remaining unclassified cells as shale (class 1)
unclassified_count = np.sum(lithology_mask == 0)
lithology_mask[lithology_mask == 0] = 1
print(f"Filled {unclassified_count} unclassified cells as shale (background)")

# =============================================================================
# CREATE ZONE MASK (fine-grained: individual HC zones)
# =============================================================================
print("\nCreating zone-level classification...")
nz, nx = lithology_mask.shape
zone_mask = np.zeros((nz, nx), dtype=np.uint8)

# Remap non-HC classes
for old_id, new_id in LITHOLOGY_TO_ZONE.items():
    mask = (lithology_mask == old_id)
    zone_mask[mask] = new_id
    count = np.sum(mask)
    if count > 0:
        print(f"  {old_id} -> {new_id}: {count:,} cells")

# Create depth/X grids for zone matching
Z_grid, X_grid = np.meshgrid(z_coords, x_coords, indexing='ij')

# Split gas sand (lithology 3) into individual zones
gas_mask = (lithology_mask == 3)
gas_indices = np.where(gas_mask)
gas_count = len(gas_indices[0])
gas_zone_counts = {}
for idx in range(gas_count):
    iz, ix = gas_indices[0][idx], gas_indices[1][idx]
    zone_id, _ = match_zone(
        Z_grid[iz, ix], vp_grid[iz, ix], density_grid[iz, ix],
        'gas', x=X_grid[iz, ix]
    )
    if zone_id is not None:
        zone_mask[iz, ix] = ZONE_CLASS_IDS[zone_id]
        gas_zone_counts[zone_id] = gas_zone_counts.get(zone_id, 0) + 1

print(f"  Gas sand -> zones: {', '.join(f'{k}:{v:,}' for k, v in sorted(gas_zone_counts.items()))}")

# Split oil sand (lithology 4) into individual zones
oil_mask = (lithology_mask == 4)
oil_indices = np.where(oil_mask)
oil_count = len(oil_indices[0])
oil_zone_counts = {}
for idx in range(oil_count):
    iz, ix = oil_indices[0][idx], oil_indices[1][idx]
    zone_id, _ = match_zone(
        Z_grid[iz, ix], vp_grid[iz, ix], density_grid[iz, ix],
        'oil', x=X_grid[iz, ix]
    )
    if zone_id is not None:
        zone_mask[iz, ix] = ZONE_CLASS_IDS[zone_id]
        oil_zone_counts[zone_id] = oil_zone_counts.get(zone_id, 0) + 1

print(f"  Oil sand -> zones: {', '.join(f'{k}:{v:,}' for k, v in sorted(oil_zone_counts.items()))}")

# Summary
unique_ids = np.unique(zone_mask)
print(f"  Zone mask unique IDs: {list(unique_ids)}")

# =============================================================================
# PLOTTING - 4 plots (Vp, Vs, Density, Classification) with shared X axis
# =============================================================================

# Create figure with 4 rows sharing x-axis, plus legend column
fig, axes = plt.subplots(4, 2, figsize=(16, 14), sharex='col',
                         gridspec_kw={'width_ratios': [14, 2], 'hspace': 0.05})

# Get the main plot axes and legend axes
ax_vp = axes[0, 0]
ax_vs = axes[1, 0]
ax_density = axes[2, 0]
ax_class = axes[3, 0]

# Turn off all legend column axes except the last one
for i in range(4):
    axes[i, 1].axis('off')

# Plot Vp
im_vp = ax_vp.imshow(
    vp_grid,
    extent=[x_coords.min(), x_coords.max(), z_coords.max(), z_coords.min()],
    aspect='auto',
    cmap='viridis',
    origin='upper'
)
plot_horizons_on_axes(ax_vp, horizons_df)
ax_vp.set_ylabel('Depth (m)', fontsize=16)
ax_vp.tick_params(axis='y', labelsize=14)
cbar_vp = fig.colorbar(im_vp, ax=axes[0, 1], location='left', pad=0.1)
cbar_vp.set_label('Vp (m/s)', fontsize=16)
cbar_vp.ax.tick_params(labelsize=14)

# Plot Vs
im_vs = ax_vs.imshow(
    vs_grid,
    extent=[x_coords.min(), x_coords.max(), z_coords.max(), z_coords.min()],
    aspect='auto',
    cmap='plasma',
    origin='upper'
)
plot_horizons_on_axes(ax_vs, horizons_df)
ax_vs.set_ylabel('Depth (m)', fontsize=16)
ax_vs.tick_params(axis='y', labelsize=14)
cbar_vs = fig.colorbar(im_vs, ax=axes[1, 1], location='left', pad=0.1)
cbar_vs.set_label('Vs (m/s)', fontsize=16)
cbar_vs.ax.tick_params(labelsize=14)

# Plot Density
im_density = ax_density.imshow(
    density_grid,
    extent=[x_coords.min(), x_coords.max(), z_coords.max(), z_coords.min()],
    aspect='auto',
    cmap='cividis',
    origin='upper'
)
plot_horizons_on_axes(ax_density, horizons_df)
ax_density.set_ylabel('Depth (m)', fontsize=16)
ax_density.tick_params(axis='y', labelsize=14)
cbar_density = fig.colorbar(im_density, ax=axes[2, 1], location='left', pad=0.1)
cbar_density.set_label('Density (g/cm³)', fontsize=16)
cbar_density.ax.tick_params(labelsize=14)

# Plot Classification
color_list = [CLASS_COLORS[c] for c in range(8)]
zone_cmap = ListedColormap(color_list)

im_class = ax_class.imshow(
    lithology_mask,
    extent=[x_coords.min(), x_coords.max(), z_coords.max(), z_coords.min()],
    aspect='auto',
    cmap=zone_cmap,
    vmin=0, vmax=7,
    origin='upper'
)
plot_horizons_on_axes(ax_class, horizons_df)
add_hc_zone_labels(ax_class, x_coords, z_coords)
ax_class.set_xlabel('X (m)', fontsize=16)
ax_class.set_ylabel('Depth (m)', fontsize=16)
ax_class.tick_params(axis='both', labelsize=14)
# Classification legend in the last legend cell - only show classes present in data
ax_legend = axes[3, 1]
present_classes = np.unique(lithology_mask)
legend_elements = []
for cls in [1, 2, 3, 4, 5, 6, 7]:  # Skip 0 (unclassified)
    if cls in present_classes:
        legend_elements.append(Patch(facecolor=CLASS_COLORS[cls], edgecolor='black', label=CLASS_NAMES[cls]))
ax_legend.legend(handles=legend_elements, loc='center left',
                 bbox_to_anchor=(-0.5, 0.5),
                 fontsize=14, title_fontsize=15, frameon=True, fancybox=True)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'zone_plot.png'), dpi=300, bbox_inches='tight')
plt.savefig(os.path.join(OUTPUT_DIR, 'zone_plot.svg'), bbox_inches='tight')
# plt.show()

# =============================================================================
# SAVE CLASSIFICATION AS STANDALONE NPZ
# =============================================================================
# Save classification data with zone-level mask and elastic grids
classification_npz_path = os.path.join(OUTPUT_DIR, 'classification_zone.npz')
np.savez_compressed(
    classification_npz_path,
    zone_mask=zone_mask,
    x_coords=x_coords,
    z_coords=z_coords,
    vp_grid=vp_grid,
    vs_grid=vs_grid,
    density_grid=density_grid,
    zone_class_ids=ZONE_CLASS_IDS,
)
print(f"Classification saved to: {classification_npz_path}")

# =============================================================================
# CLASSIFICATION-ONLY PLOT (Figure 1)
# =============================================================================
fig_class, ax_class_only = plt.subplots(figsize=(16, 10))

im_class_only = ax_class_only.imshow(
    lithology_mask,
    extent=[x_coords.min(), x_coords.max(), z_coords.max(), z_coords.min()],
    aspect='auto',
    cmap=zone_cmap,
    vmin=0, vmax=7,
    origin='upper'
)
plot_horizons_on_axes(ax_class_only, horizons_df)

# Add HC zone labels
add_hc_zone_labels(ax_class_only, x_coords, z_coords)

# Add scale bar
add_scale_bar(ax_class_only, x_coords, z_coords, length_m=1000, location='lower right')

ax_class_only.set_xlabel('X (m)', fontsize=16)
ax_class_only.set_ylabel('Depth (m)', fontsize=16)
ax_class_only.tick_params(axis='both', labelsize=14)

# Add legend - only show classes present in data
legend_elements_only = []
for cls in [1, 2, 3, 4, 5, 6, 7]:  # Skip 0 (unclassified)
    if cls in present_classes:
        legend_elements_only.append(Patch(facecolor=CLASS_COLORS[cls], edgecolor='black', label=CLASS_NAMES[cls]))
ax_class_only.legend(handles=legend_elements_only, loc='upper right', title='Lithology',
                     fontsize=14, title_fontsize=14, frameon=True, fancybox=True)

plt.tight_layout()
classification_plot_path = os.path.join(OUTPUT_DIR, 'classification_plot.png')
plt.savefig(classification_plot_path, dpi=300, bbox_inches='tight')
plt.savefig(classification_plot_path.replace('.png', '.svg'), bbox_inches='tight')
print(f"Classification plot saved to: {classification_plot_path}/.png")
