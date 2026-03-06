"""
Plot reservoir scenario models: Vp, Vs, Density, Resistivity for each scenario.
Generates PNG and SVG for each scenario .npz file.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import os

# Paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
OUTPUT_DIR = os.path.join(PROJECT_DIR, 'output')
SCENARIO_DIR = os.path.join(OUTPUT_DIR, 'scenarios')
FIGURE_DIR = os.path.join(SCENARIO_DIR, 'figures')
import glob

# =============================================================================
# HC ZONE LABELS
# =============================================================================

GAS_COLOR = '#E31A1C'
OIL_COLOR = '#33A02C'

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

LABEL_OFFSETS = {
    'A': 0, 'B': 0, 'C1': -100, 'C2': 100, 'C3': -100,
    'C4': 150, 'D1': -150, 'E1': -100, 'E2': 100,
}


def add_zone_labels(ax, x_coords, z_coords):
    """Add HC zone labels with gas/oil coloring."""
    x_min, x_max = x_coords.min(), x_coords.max()
    z_min, z_max = z_coords.min(), z_coords.max()

    for zone_id, props in HC_ZONE_CENTROIDS.items():
        x, z = props['x'], props['z']
        dz = LABEL_OFFSETS.get(zone_id, 0)
        z_label = z + dz

        if x_min <= x <= x_max and z_min <= z <= z_max:
            facecolor = GAS_COLOR if props['type'] == 'gas' else OIL_COLOR
            ax.annotate(zone_id, (x, z_label), fontsize=8, fontweight='bold',
                       ha='center', va='center', color='white',
                       bbox=dict(boxstyle='round,pad=0.2', facecolor=facecolor,
                                alpha=0.9, edgecolor='black', linewidth=0.5))


def plot_scenario(npz_file, output_dir=None):
    """
    Plot 4-panel figure (Vp, Vs, Density, Resistivity) for a scenario.
    """
    if output_dir is None:
        output_dir = os.path.dirname(npz_file)

    data = np.load(npz_file)
    vp = data['vp']
    vs = data['vs']
    density = data['density']
    resistivity = data['resistivity']
    x_coords = data['x_coords']
    z_coords = data['z_coords']
    Sw_gas = float(data['Sw_gas'])
    Sw_oil = float(data['Sw_oil'])
    scenario_name = str(data['scenario_name'])

    extent = [x_coords.min(), x_coords.max(), z_coords.max(), z_coords.min()]

    # Title
    Shc_gas = (1 - Sw_gas) * 100
    Shc_oil = (1 - Sw_oil) * 100
    if Sw_gas == Sw_oil:
        title = f'Scenario: Sw = {Sw_gas:.0%} for all zones'
    else:
        title = f'Scenario: Gas Shc={Shc_gas:.0f}% (Sw={Sw_gas:.0%}), Oil Shc={Shc_oil:.0f}% (Sw={Sw_oil:.0%})'

    # --- 4-panel figure ---
    fig, axes = plt.subplots(2, 2, figsize=(18, 12), sharex=True, sharey=True)

    # Panel (a): Vp
    ax = axes[0, 0]
    im = ax.imshow(vp, extent=extent, aspect='auto', cmap='jet',
                   vmin=1000, vmax=5000, origin='upper')
    ax.set_ylabel('Depth (m)', fontsize=11)
    ax.set_title('P-wave Velocity (Vp)', fontsize=12, fontweight='bold')
    cbar = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
    cbar.set_label('Vp (m/s)', fontsize=10)
    add_zone_labels(ax, x_coords, z_coords)
    ax.text(0.02, 0.97, '(a)', transform=ax.transAxes, fontsize=12,
            fontweight='bold', va='top', ha='left',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    # Panel (b): Vs
    ax = axes[0, 1]
    im = ax.imshow(vs, extent=extent, aspect='auto', cmap='jet',
                   vmin=0, vmax=3000, origin='upper')
    ax.set_title('S-wave Velocity (Vs)', fontsize=12, fontweight='bold')
    cbar = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
    cbar.set_label('Vs (m/s)', fontsize=10)
    add_zone_labels(ax, x_coords, z_coords)
    ax.text(0.02, 0.97, '(b)', transform=ax.transAxes, fontsize=12,
            fontweight='bold', va='top', ha='left',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    # Panel (c): Density
    ax = axes[1, 0]
    im = ax.imshow(density, extent=extent, aspect='auto', cmap='jet',
                   vmin=1.0, vmax=2.8, origin='upper')
    ax.set_xlabel('X (m)', fontsize=11)
    ax.set_ylabel('Depth (m)', fontsize=11)
    ax.set_title('Bulk Density', fontsize=12, fontweight='bold')
    cbar = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
    cbar.set_label('Density (g/cc)', fontsize=10)
    add_zone_labels(ax, x_coords, z_coords)
    ax.text(0.02, 0.97, '(c)', transform=ax.transAxes, fontsize=12,
            fontweight='bold', va='top', ha='left',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    # Panel (d): Resistivity (log scale)
    ax = axes[1, 1]
    im = ax.imshow(resistivity, extent=extent, aspect='auto', cmap='viridis',
                   norm=LogNorm(vmin=0.3, vmax=300), origin='upper')
    ax.set_xlabel('X (m)', fontsize=11)
    ax.set_title('Resistivity', fontsize=12, fontweight='bold')
    cbar = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
    cbar.set_label('Resistivity (ohm-m)', fontsize=10)
    add_zone_labels(ax, x_coords, z_coords)
    ax.text(0.02, 0.97, '(d)', transform=ax.transAxes, fontsize=12,
            fontweight='bold', va='top', ha='left',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    for ax in axes.flat:
        ax.tick_params(axis='both', labelsize=9)

    fig.suptitle(title, fontsize=14, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    base_name = os.path.splitext(os.path.basename(npz_file))[0]
    png_path = os.path.join(output_dir, f'{base_name}.png')
    plt.savefig(png_path, dpi=300, bbox_inches='tight')
    print(f"  Saved: {png_path}")
    plt.close(fig)

    return png_path


def plot_comparison(scenario_files, output_dir=None):
    """
    Plot side-by-side resistivity comparison between scenarios.
    """
    if output_dir is None:
        output_dir = os.path.dirname(scenario_files[0])

    n_scenarios = len(scenario_files)
    fig, axes = plt.subplots(1, n_scenarios, figsize=(8 * n_scenarios, 6),
                              sharey=True)
    if n_scenarios == 1:
        axes = [axes]

    for i, npz_file in enumerate(scenario_files):
        data = np.load(npz_file)
        resistivity = data['resistivity']
        x_coords = data['x_coords']
        z_coords = data['z_coords']
        Sw_gas = float(data['Sw_gas'])
        Sw_oil = float(data['Sw_oil'])
        scenario_name = str(data['scenario_name'])

        extent = [x_coords.min(), x_coords.max(), z_coords.max(), z_coords.min()]

        ax = axes[i]
        im = ax.imshow(resistivity, extent=extent, aspect='auto', cmap='viridis',
                       norm=LogNorm(vmin=0.3, vmax=300), origin='upper')
        ax.set_xlabel('X (m)', fontsize=11)
        if i == 0:
            ax.set_ylabel('Depth (m)', fontsize=11)

        if Sw_gas == Sw_oil:
            subtitle = f'Sw={Sw_gas:.0%} (all)'
        else:
            subtitle = f'Gas Sw={Sw_gas:.0%}, Oil Sw={Sw_oil:.0%}'
        ax.set_title(subtitle, fontsize=11, fontweight='bold')

        add_zone_labels(ax, x_coords, z_coords)
        ax.tick_params(axis='both', labelsize=9)

        cbar = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
        cbar.set_label('Resistivity (ohm-m)', fontsize=10)

    fig.suptitle('Resistivity Comparison Across Scenarios',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()

    out_png = os.path.join(output_dir, 'scenario_comparison_resistivity.png')
    plt.savefig(out_png, dpi=300, bbox_inches='tight')
    print(f"  Saved: {out_png}")
    plt.close(fig)


def plot_individual_properties(scenario_files, output_dir=None):
    """
    Plot each property (Vp, Vs, Density, Resistivity) as a separate figure
    comparing all scenarios side-by-side.
    """
    if output_dir is None:
        output_dir = os.path.dirname(scenario_files[0])

    # Load all scenarios
    scenarios = []
    for f in scenario_files:
        d = np.load(f)
        scenarios.append({
            'vp': d['vp'],
            'vs': d['vs'],
            'density': d['density'],
            'resistivity': d['resistivity'],
            'x_coords': d['x_coords'],
            'z_coords': d['z_coords'],
            'Sw_gas': float(d['Sw_gas']),
            'Sw_oil': float(d['Sw_oil']),
            'name': str(d['scenario_name']),
        })

    n = len(scenarios)
    extent = [scenarios[0]['x_coords'].min(), scenarios[0]['x_coords'].max(),
              scenarios[0]['z_coords'].max(), scenarios[0]['z_coords'].min()]

    properties = [
        ('vp', 'P-wave Velocity', 'm/s', 'jet', None, 1000, 5000),
        ('vs', 'S-wave Velocity', 'm/s', 'jet', None, 0, 3000),
        ('density', 'Bulk Density', 'g/cc', 'jet', None, 1.0, 2.8),
        ('resistivity', 'Resistivity', 'ohm-m', 'viridis', 'log', 0.3, 300),
    ]

    for prop_key, prop_title, unit, cmap, scale, vmin, vmax in properties:
        fig, axes = plt.subplots(n, 1, figsize=(16, 5 * n), sharex=True, sharey=True)
        if n == 1:
            axes = [axes]

        for i, scen in enumerate(scenarios):
            ax = axes[i]
            grid = scen[prop_key]

            if scale == 'log':
                im = ax.imshow(grid, extent=extent, aspect='auto', cmap=cmap,
                               norm=LogNorm(vmin=vmin, vmax=vmax), origin='upper')
            else:
                im = ax.imshow(grid, extent=extent, aspect='auto', cmap=cmap,
                               vmin=vmin, vmax=vmax, origin='upper')

            ax.set_ylabel('Depth (m)', fontsize=11)
            add_zone_labels(ax, scen['x_coords'], scen['z_coords'])

            Sw_g = scen['Sw_gas']
            Sw_o = scen['Sw_oil']
            if Sw_g == Sw_o:
                label = f'Sw={Sw_g:.0%} (all zones)'
            else:
                label = f'Gas Sw={Sw_g:.0%}, Oil Sw={Sw_o:.0%}'
            ax.set_title(label, fontsize=11, fontweight='bold')
            ax.tick_params(axis='both', labelsize=9)

            cbar = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.01)
            cbar.set_label(f'{prop_title} ({unit})', fontsize=10)

        axes[-1].set_xlabel('X (m)', fontsize=11)
        fig.suptitle(f'{prop_title} — Scenario Comparison',
                     fontsize=14, fontweight='bold', y=0.99)
        plt.tight_layout(rect=[0, 0, 1, 0.97])

        out_png = os.path.join(output_dir, f'compare_{prop_key}.png')
        plt.savefig(out_png, dpi=300, bbox_inches='tight')
        print(f"  Saved: {out_png}")
        plt.close(fig)


# =============================================================================
# MAIN
# =============================================================================

os.makedirs(FIGURE_DIR, exist_ok=True)

# Find all scenario files
scenario_files = sorted(glob.glob(os.path.join(SCENARIO_DIR, 'scenario_*.npz')))

if not scenario_files:
    print("No scenario files found. Run simulate_reservoir_scenarios.py first.")
    exit(1)

print("=" * 70)
print("PLOTTING RESERVOIR SCENARIOS")
print("=" * 70)
print(f"Found {len(scenario_files)} scenario files:")
for f in scenario_files:
    print(f"  {os.path.basename(f)}")

# 1. Plot each scenario as 4-panel figure
print("\n--- Individual scenario plots (4 panels each) ---")
for f in scenario_files:
    print(f"\nPlotting {os.path.basename(f)}...")
    plot_scenario(f, output_dir=FIGURE_DIR)

# 2. Plot resistivity comparison
print("\n--- Resistivity comparison across scenarios ---")
plot_comparison(scenario_files, output_dir=FIGURE_DIR)

# 3. Plot per-property comparison
print("\n--- Per-property comparison across scenarios ---")
plot_individual_properties(scenario_files, output_dir=FIGURE_DIR)

print("\n" + "=" * 70)
print(f"All figures saved to: {FIGURE_DIR}")
print("=" * 70)
