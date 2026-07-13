"""CSEM detectability analysis for the Marmousi2-Res.

Minimal Dipole1D Python wrapper for the CSEM detectability analysis.
Only the forward-modelling path

Per-target 1D detectability: for each representative hydrocarbon zone, take the
wet (Sw=100%) resistivity column through the zone, replace ONLY that zone's rows
with the hydrocarbon-scenario (Sw=30%) resistivity, and compute the normalized
inline-Ey amplitude anomaly with dipole1d.  Detectability criteria: anomaly > 2%
(typical CSEM repeatability) at amplitudes above a 1e-15 V/Am^2 noise floor.

The deep E1/E2 pair is probed at TWO common column positions to separate burial
depth from salt screening: x = 10400 m (salt-free column, both zones at full
thickness) and x = 11200 m (beneath the ~70 m tip of the eastern salt wedge at
2710-2780 m depth).
"""


import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import dipole1d
import numpy as np
import matplotlib.pyplot as plt

class Dipole1D():
    def __init__(self, param):
        self.nTx = param[0]
        self.nFreq = param[1]
        self.n1D = param[2]
        self.nlay1D = param[3] + 1
        self.linversion = False

        # Arrays for transmitters
        self.xTxIn = param[4][0]
        self.yTxIn = param[4][1]
        self.zTxIn = param[4][2]
        self.azimuthIn = param[5][0]
        self.dipIn = param[5][1]
        self.fTxIn = param[6]

        # Arrays for receivers
        self.x1D = param[7][0]
        self.y1D = param[7][1]
        self.z1D = param[7][2]

        # Arrays for model
        self.sig1D = np.zeros(self.nlay1D)
        self.zlay1D = np.zeros(self.nlay1D)

        self.total_n1D = 0
        for it in self.n1D:
            self.total_n1D += it

        # air
        self.sig1D[0] = 1.00000000e-13
        self.zlay1D[0] = -1e150
        self.zlay1D[1:] = param[8]

    def initialize_computation(self, n1D) -> None:
        dipole1d.dipole1d_wrapper.initialize_wrapper(
            self.nlay1D,
            n1D,
            self.linversion
        )

    # Mag Phase output (size 2xtotal_n1D)
    def run_fw(self, m):
        self.linversion = False

        result_l = np.zeros((2 * self.total_n1D), dtype=np.float64)
        # check error m cannot be zero or negative
        rho = 10**m
        self.sig1D[1:] = 1.0 / (rho)  # Convert resistivity to conductivity

        it = 0
        for iFreq in range(self.nFreq):

            self.initialize_computation(self.n1D[iFreq])
            self.ey1D = np.zeros(self.n1D[iFreq], dtype=np.complex128)

            # Compute fields and write results
            result = dipole1d.dipole1d_wrapper.comp_dipole1d_wrap(
                    self.nlay1D, self.sig1D, self.zlay1D, self.n1D[iFreq],
                    self.x1D[iFreq], self.y1D[iFreq], self.z1D[iFreq],
                    self.xTxIn, self.yTxIn, self.zTxIn,
                    self.azimuthIn, self.dipIn,
                    self.fTxIn[iFreq], self.linversion,
                    'kk_ht_201', True, False, 1.0)

            # Stack mag components first
            result_l[it:it+self.n1D[iFreq]] = np.log(np.abs(result[1]) * 1)

            # Then stack phase components
            result_l[it+self.n1D[iFreq]:it+2*self.n1D[iFreq]] = np.unwrap(np.angle(result[1]))
            # Update iterator to next frequency block
            it += 2 * self.n1D[iFreq]
        return result_l



# scenario grids live two levels up, in output/scenarios/ of the repository root
SCEN = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'output', 'scenarios')
wet = np.load(os.path.join(SCEN, 'scenario_sw100.npz'))
hc  = np.load(os.path.join(SCEN, 'scenario_sw30.npz'))
x, z = wet['x_coords'], wet['z_coords']
ZONE_ID = {'A': 10, 'B': 11, 'C1': 12, 'C2': 13, 'C3': 14, 'C4': 15,
           'D1': 16, 'D2': 17, 'E1': 18, 'E2': 19}
zm = wet['zone_mask']

def target_columns(zone, xpos):
    ix = np.argmin(np.abs(x - xpos))
    rw = wet['resistivity'][:, ix].astype(float)
    rh = rw.copy()
    rows = zm[:, ix] == ZONE_ID[zone]
    rh[rows] = hc['resistivity'][:, ix][rows]
    return rw, rh, rows.sum()

def blockavg(rho, nblock=8):
    n = (len(rho) // nblock) * nblock
    logr = np.log10(rho[:n]).reshape(-1, nblock).mean(axis=1)
    return 10**logr, z[:n:nblock]

def run_forward(rho_layers, ztops, freq, offsets, water_depth=450.0):
    nrx = len(offsets)
    # inline geometry: y-directed HED, receivers along y, so Ey is the inline field
    rx = [[np.zeros(nrx)], [offsets], [np.full(nrx, water_depth - 0.5)]]
    tx = [np.array([0.0]), np.array([0.0]), np.array([water_depth - 30.0])]
    ori = [np.array([90.0]), np.array([0.0])]
    param = [1, 1, [nrx], len(rho_layers), tx, ori, np.array([freq]), rx, np.asarray(ztops)]
    d = Dipole1D(param)
    out = d.run_fw(np.log10(np.asarray(rho_layers)))
    return np.exp(out[:nrx])

offsets = np.arange(500.0, 12001.0, 250.0)
freqs = [0.25, 1.0]

print("SKIN DEPTHS  delta = 503.3*sqrt(rho/f), rho_ob = 1.0-2.0 ohm-m")
for f in [0.1, 0.25, 1.0]:
    print(f"  f={f:5.2f} Hz  delta = {503.3*np.sqrt(1.0/f):5.0f} - {503.3*np.sqrt(2.0/f):5.0f} m")

# targets: key -> (zone, column x). The E zones share the two column positions.
targets = [('A',        'A',  3000.0),
           ('C1',       'C1', 8620.0),
           ('C4',       'C4', 10850.0),
           ('E1_nosalt', 'E1', 10400.0),
           ('E2_nosalt', 'E2', 10400.0),
           ('E1_salt',   'E1', 11200.0),
           ('E2_salt',   'E2', 11200.0)]
res = {}
for key, zone, xpos in targets:
    rw, rh, nrows = target_columns(zone, xpos)
    rW, zW = blockavg(rw); rH, zH = blockavg(rh)
    rows = np.where(zm[:, np.argmin(np.abs(x - xpos))] == ZONE_ID[zone])[0]
    ztop, zbot = z[rows.min()], z[rows.max()]
    salt = ((z >= 2400) & (z <= 2900) & (rw > 100)).sum() * (z[1] - z[0])
    print(f"\n{key} (zone {zone}, x={xpos:.0f} m): {ztop:.0f}-{zbot:.0f} m depth "
          f"({ztop-450:.0f} m below seafloor), thickness {zbot-ztop:.0f} m, "
          f"salt in 2400-2900 m band: {salt:.0f} m, "
          f"Rt wet={np.median(rw[rows]):.1f} -> hc={np.median(rh[rows]):.1f} ohm-m")
    for f in freqs:
        aW = run_forward(rW, zW, f, offsets)
        aH = run_forward(rH, zH, f, offsets)
        nrm = aH / aW
        ok = (np.abs(nrm - 1) > 0.02) & (aH > 1e-15)
        pk = np.argmax(np.abs(nrm - 1))
        rng = f"{offsets[ok].min():.0f}-{offsets[ok].max():.0f} m" if ok.any() else "none"
        print(f"  f={f:4.2f} Hz  max anomaly {100*np.abs(nrm[pk]-1):6.1f}% at {offsets[pk]:.0f} m "
              f"(|E|={aH[pk]:.2e})  detectable: {rng}")
        res[(key, f)] = nrm

np.savez(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'detectability_results.npz'),
         offsets=offsets, **{f"{k}_f{f}": v for (k, f), v in res.items()})
print("\nDONE")


"""Figure: 1D CSEM normalized-amplitude detectability for Marmousi2-Res targets."""

plt.rcParams.update({'font.size': 13, 'axes.titlesize': 13, 'axes.labelsize': 13,
                     'xtick.labelsize': 13, 'ytick.labelsize': 13,
                     'font.family': 'serif',
                     'font.serif': ['STIXGeneral', 'DejaVu Serif'],
                     'mathtext.fontset': 'stix'})

d = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'detectability_results.npz'))
off = d['offsets'] / 1000.0

keys = ['A', 'C1', 'C4', 'E1_nosalt', 'E2_nosalt', 'E1_salt', 'E2_salt']
labels = {
    'A':         'A (gas, 606 m bsf)',
    'C1':        'C1 (gas, 818 m bsf)',
    'C4':        'C4 (gas, 1562 m bsf)',
    'E1_nosalt': 'E1 (gas, 2508 m bsf), no salt',
    'E2_nosalt': 'E2 (oil, 2548 m bsf), no salt',
    'E1_salt':   'E1, beneath salt tongue',
    'E2_salt':   'E2, beneath salt tongue',
}
colors = {'A': '#0072B2', 'C1': '#009E73', 'C4': '#E69F00',
          'E1_nosalt': '#D55E00', 'E2_nosalt': '#CC79A7',
          'E1_salt': '#D55E00', 'E2_salt': '#CC79A7'}
styles = {k: ('--' if k.endswith('_salt') else '-') for k in keys}

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, f in zip(axes, [0.25, 1.0]):
    for k in keys:
        ax.plot(off, d[f'{k}_f{f}'], color=colors[k], lw=1.8, ls=styles[k],
                label=labels[k])
    ax.axhspan(0.98, 1.02, color='0.85', zorder=0)
    ax.axhline(1.0, color='0.4', lw=0.8, ls=':')
    ax.set_title(f'$f$ = {f} Hz')
    ax.set_xlabel('Source–receiver offset (km)')
    ax.set_xlim(0.5, 12)
    ax.grid(alpha=0.25, lw=0.5)
axes[0].set_ylabel('Normalized amplitude  $|E_{\\mathrm{hc}}|/|E_{\\mathrm{wet}}|$')
handles, leg_labels = axes[0].get_legend_handles_labels()
fig.legend(handles, leg_labels, fontsize=13, loc='lower center', ncol=4,
           columnspacing=1.2, handlelength=1.6, frameon=False,
           bbox_to_anchor=(0.5, -0.02))
axes[1].annotate('repeatability band ($\\pm$2%)',
                 xy=(10.5, 0.985), xytext=(10.5, 0.90),
                 fontsize=13, color='0.25', ha='center', va='top',
                 arrowprops=dict(arrowstyle='->', color='0.4', lw=0.9),
                 bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='0.7', lw=0.6))
fig.tight_layout(rect=(0, 0.13, 1, 1))
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'csem_detectability.png')
fig.savefig(out, dpi=300, bbox_inches='tight')
print('saved', out)
