#!/usr/bin/env bash
# Run the full Marmousi2-Res workflow in order.
# Script 1 (lithology classification) requires Marmousi2 SEGY files and is skipped by default.
# Usage: bash run_all.sh [--with-segy]

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

WITH_SEGY=false
for arg in "$@"; do
    [[ "$arg" == "--with-segy" ]] && WITH_SEGY=true
done

echo "=============================="
echo " Marmousi2-Res full workflow"
echo "=============================="

if $WITH_SEGY; then
    echo "[1/5] Lithology classification (requires SEGY files)..."
    python scripts/1_plot_zones.py
else
    echo "[1/5] Skipping 1_plot_zones.py (pass --with-segy to run)"
fi

echo "[2/5] Rock physics back-calculation..."
python scripts/back_calculate.py

echo "[3/5] Reservoir scenario simulation..."
python scripts/2_simulate_reservoir_scenarios.py

echo "[4/5] Scenario visualization..."
python scripts/3_plot_scenarios.py

echo "[5/5] Sensitivity comparison..."
python scripts/sensitivity_comparison.py

echo ""
echo "Done. Outputs written to output/ and tables/."
